import express from "express";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import multer from "multer";
import { z } from "zod";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT || 8080);
const MCP_ACCESS_TOKEN = process.env.MCP_ACCESS_TOKEN || "";
const PIXABAY_API_KEY = process.env.PIXABAY_API_KEY || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

function resolveDataDir() {
  const candidates = ["/data", "/tmp/vigilant-data"];
  for (const dir of candidates) {
    try {
      fs.mkdirSync(path.join(dir, "jobs"), { recursive: true });
      fs.accessSync(dir, fs.constants.W_OK);
      return dir;
    } catch {
      // try next candidate
    }
  }
  return "/tmp";
}

const DATA_DIR = resolveDataDir();
const JOBS_DIR = path.join(DATA_DIR, "jobs");

function getJobDir(jobId) {
  const cleanId = String(jobId || "").replace(/[^a-zA-Z0-9_-]/g, "");
  if (!cleanId) throw new Error("Invalid jobId");
  const dir = path.join(JOBS_DIR, cleanId);
  fs.mkdirSync(path.join(dir, "assets"), { recursive: true });
  return dir;
}

function isAuthorized(req) {
  if (!MCP_ACCESS_TOKEN) return true;
  const authHeader = req.headers.authorization || "";
  const tokenFromHeader = authHeader.startsWith("Bearer ")
    ? authHeader.slice(7).trim()
    : "";
  const tokenFromQuery = typeof req.query.token === "string" ? req.query.token.trim() : "";
  return tokenFromHeader === MCP_ACCESS_TOKEN || tokenFromQuery === MCP_ACCESS_TOKEN;
}

function escapeFfText(str = "") {
  return String(str)
    .replace(/\\/g, "\\\\")
    .replace(/:/g, "\\:")
    .replace(/'/g, "\\'")
    .replace(/\[/g, "\\[")
    .replace(/\]/g, "\\]")
    .replace(/%/g, "\\%")
    .replace(/\r?\n/g, " ")
    .trim();
}

async function extractAudioWav(inputPath, outWavPath) {
  await execFileAsync("ffmpeg", [
    "-y",
    "-i",
    inputPath,
    "-vn",
    "-ac",
    "1",
    "-ar",
    "16000",
    "-c:a",
    "pcm_s16le",
    outWavPath,
  ]);
  return outWavPath;
}

async function callGroqAudioEndpoint(endpointUrl, audioPath, extraFields = {}) {
  if (!GROQ_API_KEY) {
    throw new Error("GROQ_API_KEY is not set on Railway");
  }
  const fileBuffer = fs.readFileSync(audioPath);
  const blob = new Blob([fileBuffer], { type: "audio/wav" });
  const form = new FormData();
  form.append("file", blob, path.basename(audioPath));
  form.append("model", "whisper-large-v3-turbo");
  for (const [key, val] of Object.entries(extraFields)) {
    if (val !== undefined && val !== null && val !== "") {
      form.append(key, String(val));
    }
  }

  const res = await fetch(endpointUrl, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${GROQ_API_KEY}`,
    },
    body: form,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Groq API error (${res.status}): ${errText}`);
  }
  return res.json();
}

function buildSrtFromSegments(segments = []) {
  const fmt = (sec = 0) => {
    const msTotal = Math.max(0, Math.round(Number(sec) * 1000));
    const hrs = Math.floor(msTotal / 3600000);
    const mins = Math.floor((msTotal % 3600000) / 60000);
    const secs = Math.floor((msTotal % 60000) / 1000);
    const ms = msTotal % 1000;
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
  };

  return segments
    .map((seg, idx) => {
      const text = (seg.text || "").trim();
      if (!text) return null;
      return `${idx + 1}\n${fmt(seg.start)} --> ${fmt(seg.end)}\n${text}\n`;
    })
    .filter(Boolean)
    .join("\n");
}

function createMcpServer() {
  const server = new McpServer({
    name: "vigilant-train-studio",
    version: "2.0.0",
  });

  server.tool(
    "list_jobs",
    "List recent video editing jobs stored in persistent storage",
    {},
    async () => {
      const entries = fs.existsSync(JOBS_DIR)
        ? fs.readdirSync(JOBS_DIR, { withFileTypes: true }).filter((d) => d.isDirectory())
        : [];
      const jobs = entries.map((d) => {
        const jobPath = path.join(JOBS_DIR, d.name);
        const files = fs.readdirSync(jobPath);
        return { jobId: d.name, files };
      });
      return {
        content: [{ type: "text", text: JSON.stringify({ dataDir: DATA_DIR, jobs }, null, 2) }],
      };
    }
  );

  server.tool(
    "download_source_video",
    "Download a source video from a direct URL into a persistent job folder and return jobId",
    {
      videoUrl: z.string().url().describe("Direct URL to a 20-40s source video"),
      jobId: z.string().optional().describe("Optional custom job ID"),
    },
    async ({ videoUrl, jobId }) => {
      const id = jobId || `job_${crypto.randomUUID().slice(0, 8)}`;
      const dir = getJobDir(id);
      const sourcePath = path.join(dir, "source.mp4");

      const res = await fetch(videoUrl);
      if (!res.ok) {
        throw new Error(`Failed to download video (${res.status})`);
      }
      const arrayBuf = await res.arrayBuffer();
      fs.writeFileSync(sourcePath, Buffer.from(arrayBuf));

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ jobId: id, sourcePath, bytes: arrayBuf.byteLength }, null, 2),
          },
        ],
      };
    }
  );

  server.tool(
    "transcribe_clip",
    "Extract audio from a job's video/audio and transcribe it with Groq whisper-large-v3-turbo",
    {
      jobId: z.string().describe("Job ID in persistent storage"),
      language: z.string().optional().describe("Optional ISO language code (e.g. en, hi)"),
    },
    async ({ jobId, language }) => {
      const dir = getJobDir(jobId);
      const candidates = ["source.mp4", "source.mov", "source.webm", "source.mp3", "source.wav"]
        .map((f) => path.join(dir, f))
        .filter((p) => fs.existsSync(p));

      if (candidates.length === 0) {
        throw new Error(`No source media found for job ${jobId}`);
      }

      const wavPath = path.join(dir, "audio_16k.wav");
      await extractAudioWav(candidates[0], wavPath);

      const result = await callGroqAudioEndpoint(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        wavPath,
        {
          response_format: "verbose_json",
          timestamp_granularities: "segment",
          ...(language ? { language } : {}),
        }
      );

      const transcriptPath = path.join(dir, "transcript.json");
      const srtPath = path.join(dir, "captions.srt");
      fs.writeFileSync(transcriptPath, JSON.stringify(result, null, 2));
      fs.writeFileSync(srtPath, buildSrtFromSegments(result.segments || []));

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                jobId,
                text: result.text || "",
                segments: result.segments || [],
                srtSaved: true,
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  server.tool(
    "translate_clip_to_english",
    "Extract audio from a job's media and translate spoken speech into English using Groq",
    {
      jobId: z.string().describe("Job ID in persistent storage"),
    },
    async ({ jobId }) => {
      const dir = getJobDir(jobId);
      const candidates = ["source.mp4", "source.mov", "source.webm", "source.mp3", "source.wav"]
        .map((f) => path.join(dir, f))
        .filter((p) => fs.existsSync(p));

      if (candidates.length === 0) {
        throw new Error(`No source media found for job ${jobId}`);
      }

      const wavPath = path.join(dir, "audio_16k.wav");
      if (!fs.existsSync(wavPath)) {
        await extractAudioWav(candidates[0], wavPath);
      }

      const result = await callGroqAudioEndpoint(
        "https://api.groq.com/openai/v1/audio/translations",
        wavPath,
        {
          response_format: "verbose_json",
        }
      );

      const translationPath = path.join(dir, "translation_en.json");
      fs.writeFileSync(translationPath, JSON.stringify(result, null, 2));

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                jobId,
                englishText: result.text || "",
                segments: result.segments || [],
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  server.tool(
    "search_pixabay_media",
    "Search Pixabay for B-roll videos or images",
    {
      query: z.string().describe("Search keywords for B-roll"),
      mediaType: z.enum(["video", "image"]).default("video"),
      perPage: z.number().min(1).max(15).default(5),
    },
    async ({ query, mediaType, perPage }) => {
      if (!PIXABAY_API_KEY) {
        throw new Error("PIXABAY_API_KEY is not set on Railway");
      }
      const base =
        mediaType === "image"
          ? "https://pixabay.com/api/"
          : "https://pixabay.com/api/videos/";
      const url = `${base}?key=${encodeURIComponent(PIXABAY_API_KEY)}&q=${encodeURIComponent(query)}&per_page=${perPage}&safesearch=true`;

      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Pixabay search failed (${res.status})`);
      }
      const data = await res.json();

      const items = (data.hits || []).map((hit) => {
        if (mediaType === "image") {
          return {
            id: hit.id,
            tags: hit.tags,
            previewUrl: hit.previewURL,
            downloadUrl: hit.largeImageURL || hit.webformatURL,
            width: hit.imageWidth,
            height: hit.imageHeight,
          };
        }
        const v = hit.videos?.medium || hit.videos?.large || hit.videos?.small || {};
        return {
          id: hit.id,
          tags: hit.tags,
          duration: hit.duration,
          downloadUrl: v.url,
          width: v.width,
          height: v.height,
        };
      });

      return {
        content: [{ type: "text", text: JSON.stringify({ query, mediaType, items }, null, 2) }],
      };
    }
  );

  server.tool(
    "download_broll_asset",
    "Download a selected B-roll video or image into /data/jobs/<jobId>/assets/",
    {
      jobId: z.string().describe("Target job ID"),
      assetUrl: z.string().url().describe("Direct media URL from Pixabay or verified source"),
      filename: z.string().describe("Output filename inside assets folder, e.g. broll_1.mp4 or graphic_1.jpg"),
    },
    async ({ jobId, assetUrl, filename }) => {
      const dir = getJobDir(jobId);
      const safeName = path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, "_");
      const outPath = path.join(dir, "assets", safeName);

      const res = await fetch(assetUrl);
      if (!res.ok) {
        throw new Error(`Failed to download asset (${res.status})`);
      }
      const buf = Buffer.from(await res.arrayBuffer());
      fs.writeFileSync(outPath, buf);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ jobId, assetFile: safeName, outPath, bytes: buf.length }, null, 2),
          },
        ],
      };
    }
  );

  server.tool(
    "render_short_reel",
    "Render a 9:16 (1080x1920) vertical reel using FFmpeg with cobalt blue (#0047AB), white (#FFFFFF), and black (#000000) styling, optional B-roll mix, and headline/caption text",
    {
      jobId: z.string().describe("Job ID containing source.mp4 and optional assets"),
      headline: z.string().max(90).optional().describe("High-contrast top/header hook line"),
      captionLine: z.string().max(160).optional().describe("Key caption or summary line burned onto the frame"),
      brollAssetName: z.string().optional().describe("Optional downloaded filename inside assets/ to overlay or cut in"),
      brollStartSec: z.number().min(0).default(2).describe("Start time in seconds for B-roll segment"),
      brollDurationSec: z.number().min(1).max(30).default(5).describe("Duration in seconds for B-roll segment"),
      durationSec: z.number().min(5).max(90).optional().describe("Optional trim duration in seconds"),
    },
    async ({
      jobId,
      headline,
      captionLine,
      brollAssetName,
      brollStartSec,
      brollDurationSec,
      durationSec,
    }) => {
      const dir = getJobDir(jobId);
      const sourcePath = path.join(dir, "source.mp4");
      if (!fs.existsSync(sourcePath)) {
        throw new Error(`source.mp4 not found for job ${jobId}`);
      }

      const finalPath = path.join(dir, "final_9x16.mp4");
      const brollPath = brollAssetName ? path.join(dir, "assets", path.basename(brollAssetName)) : null;
      const hasBroll = Boolean(brollPath && fs.existsSync(brollPath));

      const filters = [
        "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[base]",
      ];
      let currentLabel = "base";

      if (hasBroll) {
        const endSec = brollStartSec + brollDurationSec;
        filters.push(
          "[1:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[broll]"
        );
        filters.push(
          `[${currentLabel}][broll]overlay=0:0:enable='between(t,${brollStartSec},${endSec})'[v_broll]`
        );
        currentLabel = "v_broll";
      }

      if (headline) {
        filters.push(
          `[${currentLabel}]drawbox=x=60:y=150:w=960:h=120:color=0x0047AB@0.92:t=fill[v_bar]`
        );
        filters.push(
          `[v_bar]drawtext=text='${escapeFfText(headline)}':fontcolor=white:fontsize=42:x=(w-text_w)/2:y=188[v_head]`
        );
        currentLabel = "v_head";
      }

      if (captionLine) {
        filters.push(
          `[${currentLabel}]drawbox=x=70:y=1520:w=940:h=150:color=0x000000@0.78:t=fill[v_capbox]`
        );
        filters.push(
          `[v_capbox]drawtext=text='${escapeFfText(captionLine)}':fontcolor=white:fontsize=38:x=(w-text_w)/2:y=1572[v_cap]`
        );
        currentLabel = "v_cap";
      }

      const args = ["-y", "-i", sourcePath];
      if (hasBroll) {
        args.push("-i", brollPath);
      }
      args.push(
        "-filter_complex",
        filters.join(";"),
        "-map",
        `[${currentLabel}]`,
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-b:a",
        "128k"
      );
      if (durationSec) {
        args.push("-t", String(durationSec));
      }
      args.push(finalPath);

      await execFileAsync("ffmpeg", args);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                jobId,
                outputFile: "final_9x16.mp4",
                outputPath: finalPath,
                downloadEndpoint: `/jobs/${jobId}/final_9x16.mp4`,
                usedBroll: hasBroll,
              },
              null,
              2
            ),
          },
        ],
      };
    }
  );

  return server;
}

const app = express();
app.use(express.json({ limit: "25mb" }));

const upload = multer({
  storage: multer.diskStorage({
    destination: (req, _file, cb) => {
      try {
        const id = req.body.jobId || `job_${crypto.randomUUID().slice(0, 8)}`;
        req.assignedJobId = id;
        cb(null, getJobDir(id));
      } catch (err) {
        cb(err);
      }
    },
    filename: (_req, _file, cb) => cb(null, "source.mp4"),
  }),
  limits: { fileSize: 150 * 1024 * 1024 },
});

app.get("/health", (_req, res) => {
  res.json({ ok: true, dataDir: DATA_DIR });
});

app.post("/upload", upload.single("video"), (req, res) => {
  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  if (!req.file) {
    return res.status(400).json({ error: "Missing video file field 'video'" });
  }
  return res.json({
    ok: true,
    jobId: req.assignedJobId,
    savedPath: req.file.path,
  });
});

app.get("/jobs/:jobId/:filename", (req, res) => {
  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  try {
    const dir = getJobDir(req.params.jobId);
    const safeName = path.basename(req.params.filename);
    const filePath = path.join(dir, safeName);
    if (!fs.existsSync(filePath)) {
      return res.status(404).json({ error: "File not found" });
    }
    return res.download(filePath);
  } catch {
    return res.status(400).json({ error: "Invalid request" });
  }
});

app.all("/mcp", async (req, res) => {
  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  try {
    const server = createMcpServer();
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined,
    });
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (err) {
    console.error("MCP request error:", err);
    if (!res.headersSent) {
      res.status(500).json({ error: err?.message || "MCP server error" });
    }
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Vigilant Train MCP server listening on port ${PORT} using ${DATA_DIR}`);
});
            
