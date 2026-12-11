
import express from "express";
import multer from "multer";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import fs from "node:fs/promises";
import path from "node:path";
import crypto from "node:crypto";

const app = express();
const exec = promisify(execFile);

const PORT = process.env.PORT || 3000;
const PIXABAY_KEY = process.env.PIXABAY_API_KEY;
const ACCESS_TOKEN = process.env.MCP_ACCESS_TOKEN;
const GROQ_KEY = process.env.GROQ_API_KEY;

const BASE = "/tmp/podcast-edit";
const UPLOADS = path.join(BASE, "uploads");
const AUDIO = path.join(BASE, "audio");
const BROLL = path.join(BASE, "broll");
const OUTPUT = path.join(BASE, "output");

await Promise.all(
  [UPLOADS, AUDIO, BROLL, OUTPUT].map(dir =>
    fs.mkdir(dir, { recursive: true })
  )
);

app.use(express.json({ limit: "2mb" }));

function authorized(req) {
  return Boolean(
    ACCESS_TOKEN &&
    req.headers.authorization === `Bearer ${ACCESS_TOKEN}`
  );
}

function requireAuth(req, res, next) {
  if (!authorized(req)) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
}

function safeName(name) {
  return name.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 100);
}

let latestTranscript = null;

const upload = multer({
  dest: UPLOADS,
  limits: { fileSize: 100 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const allowed = [
      "video/mp4", "video/quicktime", "video/webm",
      "audio/mpeg", "audio/mp3", "audio/wav",
      "audio/mp4", "audio/x-m4a", "audio/aac"
    ];
    cb(null, allowed.includes(file.mimetype));
  }
});

app.get("/", (req, res) => {
  res.type("html").send(`<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Podcast Transcriber</title>
<style>
body{font-family:Arial;max-width:600px;margin:35px auto;padding:20px;background:#111;color:white}
input,button{box-sizing:border-box;width:100%;padding:14px;margin:10px 0;border-radius:8px}
button{background:#4169e1;color:white;border:0;font-weight:bold}
small{color:#aaa} pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style>
</head>
<body>
<h2>Podcast Transcriber</h2>
<p>Upload a podcast video or audio file to generate a transcript.</p>
<label>Railway access token</label>
<input id="token" type="password" placeholder="Your MCP access token">
<label>Podcast file</label>
<input id="file" type="file" accept="video/*,audio/*">
<button onclick="uploadFile()">Upload and transcribe</button>
<p id="status"></p>
<pre id="result"></pre>
<script>
async function uploadFile(){
 const token=document.getElementById('token').value;
 const file=document.getElementById('file').files[0];
 const status=document.getElementById('status');
 const result=document.getElementById('result');
 if(!token||!file){status.textContent='Enter your token and choose a file.';return;}
 const data=new FormData();data.append('media',file);
 status.textContent='Uploading and transcribing. Please wait...';
 result.textContent='';
 try{
  const response=await fetch('/upload',{method:'POST',headers:{Authorization:'Bearer '+token},body:data});
  const json=await response.json();
  if(!response.ok)throw new Error(json.error||'Upload failed');
  status.textContent='Transcription complete.';
  result.textContent=json.transcript;
 }catch(e){status.textContent='Error: '+e.message;}
}
</script>
</body>
</html>`);
});

app.get("/health", (req, res) => {
  res.json({
    status: "running",
    ffmpeg: "configured",
    pixabay: Boolean(PIXABAY_KEY),
    groq: Boolean(GROQ_KEY)
  });
});

function makeSrt(segments = []) {
  const stamp = seconds => {
    const ms = Math.max(0, Math.round(seconds * 1000));
    const h = String(Math.floor(ms / 3600000)).padStart(2, "0");
    const m = String(Math.floor((ms % 3600000) / 60000)).padStart(2, "0");
    const s = String(Math.floor((ms % 60000) / 1000)).padStart(2, "0");
    const milli = String(ms % 1000).padStart(3, "0");
    return `${h}:${m}:${s},${milli}`;
  };

  return segments.map((seg, i) =>
    `${i + 1}\n${stamp(seg.start)} --> ${stamp(seg.end)}\n${(seg.text || "").trim()}`
  ).join("\n\n");
}

async function transcribeFile(filePath) {
  if (!GROQ_KEY) throw new Error("GROQ_API_KEY is missing in Railway.");

  const audioPath = path.join(AUDIO, `${crypto.randomUUID()}.mp3`);

  await exec("ffmpeg", [
    "-y", "-i", filePath,
    "-vn", "-ac", "1", "-ar", "16000",
    "-b:a", "64k", audioPath
  ]);

  const audioBuffer = await fs.readFile(audioPath);
  if (audioBuffer.length > 24 * 1024 * 1024) {
    throw new Error("Audio is larger than 24 MB. Use a shorter or smaller file.");
  }

  const form = new FormData();
  form.append("file", new Blob([audioBuffer], { type: "audio/mpeg" }), "podcast.mp3");
  form.append("model", "whisper-large-v3-turbo");
  form.append("response_format", "verbose_json");
  form.append("timestamp_granularities[]", "segment");

  const response = await fetch(
    "https://api.groq.com/openai/v1/audio/transcriptions",
    {
      method: "POST",
      headers: { Authorization: `Bearer ${GROQ_KEY}` },
      body: form
    }
  );

  if (!response.ok) {
    throw new Error(`Groq transcription failed: ${await response.text()}`);
  }

  const data = await response.json();
  const segments = data.segments || [];

  const transcript = {
    language: data.language || "unknown",
    text: data.text || "",
    segments,
    srt: makeSrt(segments)
  };

  latestTranscript = transcript;

  await fs.writeFile(
    path.join(OUTPUT, "latest-transcript.json"),
    JSON.stringify(transcript, null, 2)
  );

  await fs.writeFile(
    path.join(OUTPUT, "latest-transcript.srt"),
    transcript.srt
  );

  await fs.unlink(audioPath).catch(() => {});
  return transcript;
}

app.post("/upload", requireAuth, upload.single("media"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "Choose a supported audio or video file." });
  }

  try {
    const transcript = await transcribeFile(req.file.path);
    res.json({
      success: true,
      language: transcript.language,
      transcript: transcript.text,
      segments: transcript.segments,
      message: "Transcription completed."
    });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: error.message });
  } finally {
    await fs.unlink(req.file.path).catch(() => {});
  }
});

async function pixabaySearch(type, query, perPage) {
  if (!PIXABAY_KEY) throw new Error("PIXABAY_API_KEY is missing.");

  const endpoint = type === "videos"
    ? "https://pixabay.com/api/videos/"
    : "https://pixabay.com/api/";

  const params = new URLSearchParams({
    key: PIXABAY_KEY,
    q: query,
    per_page: String(perPage),
    safesearch: "true"
  });

  const response = await fetch(`${endpoint}?${params}`);
  if (!response.ok) throw new Error(`Pixabay HTTP ${response.status}`);

  const data = await response.json();

  if (type === "videos") {
    return (data.hits || []).map(item => ({
      id: item.id,
      tags: item.tags,
      duration: item.duration,
      preview: item.videos?.tiny?.url,
      downloadUrl: item.videos?.medium?.url || item.videos?.small?.url,
      width: item.videos?.medium?.width,
      height: item.videos?.medium?.height,
      pageURL: item.pageURL
    }));
  }

  return (data.hits || []).map(item => ({
    id: item.id,
    tags: item.tags,
    preview: item.webformatURL,
    image: item.largeImageURL,
    width: item.imageWidth,
    height: item.imageHeight,
    pageURL: item.pageURL
  }));
}

async function downloadPixabayVideo(url) {
  const parsed = new URL(url);

  if (
    parsed.protocol !== "https:" ||
    parsed.hostname !== "cdn.pixabay.com" ||
    !parsed.pathname.startsWith("/video/")
  ) {
    throw new Error("Only direct Pixabay CDN video URLs are accepted.");
  }

  const response = await fetch(url);
  if (!response.ok) throw new Error(`Download failed: HTTP ${response.status}`);

  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("video") && !url.endsWith(".mp4")) {
    throw new Error("The URL did not return a video.");
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length > 100 * 1024 * 1024) {
    throw new Error("Video exceeds the 100 MB download limit.");
  }

  const filename = `${crypto.randomUUID()}.mp4`;
  const filePath = path.join(BROLL, filename);
  await fs.writeFile(filePath, buffer);

  return { filename, size: buffer.length, filePath };
}

app.all("/mcp", async (req, res) => {
  if (!authorized(req)) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  const server = new McpServer({
    name: "podcast-broll-transcriber",
    version: "2.0.0"
  });

  server.registerTool(
    "search_pixabay_videos",
    {
      description: "Search Pixabay stock videos for podcast B-roll.",
      inputSchema: {
        query: z.string().min(1).max(100),
        perPage: z.number().int().min(3).max(10).optional()
      }
    },
    async ({ query, perPage = 6 }) => {
      const videos = await pixabaySearch("videos", query, perPage);
      return {
        content: [{ type: "text", text: JSON.stringify(videos, null, 2) }]
      };
    }
  );

  server.registerTool(
    "search_pixabay_images",
    {
      description: "Search Pixabay stock images and return image preview URLs.",
      inputSchema: {
        query: z.string().min(1).max(100),
        perPage: z.number().int().min(3).max(10).optional()
      }
    },
    async ({ query, perPage = 6 }) => {
      const images = await pixabaySearch("images", query, perPage);
      return {
        content: [{ type: "text", text: JSON.stringify(images, null, 2) }]
      };
    }
  );

  server.registerTool(
    "download_pixabay_video",
    {
      description: "Download a selected Pixabay video into the Railway B-roll workspace.",
      inputSchema: {
        url: z.string().url()
      }
    },
    async ({ url }) => {
      const result = await downloadPixabayVideo(url);
      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            success: true,
            filename: result.filename,
            sizeBytes: result.size,
            note: "Video saved in the Railway temporary B-roll workspace."
          }, null, 2)
        }]
      };
    }
  );

  server.registerTool(
    "get_latest_transcript",
    {
      description: "Retrieve the latest podcast transcript with timestamps and SRT subtitles.",
      inputSchema: {}
    },
    async () => {
      let transcript = latestTranscript;

      if (!transcript) {
        try {
          transcript = JSON.parse(
            await fs.readFile(path.join(OUTPUT, "latest-transcript.json"), "utf8")
          );
        } catch {
          return {
            content: [{ type: "text", text: "No transcript is available. Upload a podcast at the server homepage first." }]
          };
        }
      }

      return {
        content: [{
          type: "text",
          text: JSON.stringify(transcript, null, 2)
        }]
      };
    }
  );

  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined
  });

  res.on("close", () => {
    transport.close().catch(() => {});
    server.close().catch(() => {});
  });

  try {
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("MCP error:", error);
    if (!res.headersSent) {
      res.status(500).json({ error: "MCP server error" });
    }
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Podcast editing server listening on ${PORT}`);
});
