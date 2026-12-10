
import express from "express";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
app.use(express.json());

const PORT = process.env.PORT || 3000;
const PIXABAY_KEY = process.env.PIXABAY_API_KEY;
const ACCESS_TOKEN = process.env.MCP_ACCESS_TOKEN;

app.get("/", (req, res) => {
  res.send("Pixabay MCP server is running.");
});

app.all("/mcp", async (req, res) => {
  if (!ACCESS_TOKEN || req.headers.authorization !== `Bearer ${ACCESS_TOKEN}`) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  if (!PIXABAY_KEY) {
    return res.status(500).json({ error: "Pixabay API key is missing" });
  }

  const server = new McpServer({
    name: "pixabay-broll",
    version: "1.0.0"
  });

  server.registerTool(
    "search_pixabay_videos",
    {
      description: "Search Pixabay for relevant stock B-roll videos. Returns video preview and download URLs.",
      inputSchema: {
        query: z.string().min(1).max(100),
        perPage: z.number().int().min(3).max(10).optional()
      }
    },
    async ({ query, perPage = 6 }) => {
      const params = new URLSearchParams({
        key: PIXABAY_KEY,
        q: query,
        per_page: String(perPage),
        safesearch: "true"
      });

      const response = await fetch(
        `https://pixabay.com/api/videos/?${params}`
      );

      if (!response.ok) {
        throw new Error(`Pixabay returned HTTP ${response.status}`);
      }

      const data = await response.json();

      const videos = (data.hits || []).map(video => ({
        id: video.id,
        tags: video.tags,
        duration: video.duration,
        width: video.videos?.medium?.width,
        height: video.videos?.medium?.height,
        preview: video.videos?.tiny?.url,
        downloadUrl:
          video.videos?.medium?.url ||
          video.videos?.small?.url ||
          video.videos?.large?.url,
        sourcePage: video.pageURL
      }));

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            totalResults: data.totalHits,
            videos
          }, null, 2)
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
    console.error(error);
    if (!res.headersSent) {
      res.status(500).json({ error: "MCP server error" });
    }
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Pixabay MCP listening on ${PORT}`);
});
