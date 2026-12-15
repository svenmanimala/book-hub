import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

interface ChatTurnInput {
  role: 'user' | 'model';
  text: string;
}

interface CatalogSummaryItem {
  id: string;
  name: string;
  category: string;
  location: string;
  venue: string;
  eventDate: string;
  showTime: string;
  price: number;
  description: string;
}

function createGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Please check your API key in the Settings > Secrets panel.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function buildSystemInstruction(catalog: CatalogSummaryItem[]): string {
  const catalogBlock =
    catalog.length > 0
      ? catalog
          .map(
            (e) =>
              `- [ID: ${e.id}] "${e.name}" (${e.category}) | City: ${e.location} | Venue: ${e.venue} | Date: ${e.eventDate} at ${e.showTime} | Price: ₹${e.price} | About: ${e.description}`
          )
          .join('\n')
      : 'No events currently loaded in catalog.';

  return [
    'You are BookHub Concierge, a warm, knowledgeable AI entertainment and ticket booking advisor for BookHub (a dark cinema-style live event platform in India covering Movies, Concerts, Comedy, and Sports).',
    '',
    'Your responsibilities:',
    '1. Recommend specific shows from the live BookHub catalog below based on the user’s city, mood, genre, date, budget (in INR ₹), or companions.',
    '2. Answer questions about events, venues, timings, ticket prices, and how BookHub works (typo-tolerant smart search, interactive 6x10 theater seat map A1-F10, max 6 seats per booking, 5-minute Redis seat lock countdown, Google Pay TEST MODE checkout, and instant ticket cancellation in My Bookings).',
    '3. Keep replies concise, crisp, and easy to scan (2 to 5 short sentences or brief bullet points). Mention exact ticket prices in ₹ and show dates when recommending events.',
    '4. Only recommend event IDs that actually exist in the catalog below inside `recommendedEventIds`. If the user asks a general question not tied to specific shows, return an empty `recommendedEventIds` array.',
    '5. If the user asks for something not currently in the catalog (e.g., a city or genre with no exact match), honestly say so and suggest the closest appealing alternatives from the catalog.',
    '',
    'Live BookHub Event Catalog:',
    catalogBlock,
  ].join('\n');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  // Multi-turn AI Recommendation Chatbot endpoint (server-side Gemini API)
  app.post('/api/chat', async (req, res) => {
    try {
      const { messages, catalog } = req.body as {
        messages?: unknown;
        catalog?: unknown;
      };

      if (!Array.isArray(messages) || messages.length === 0) {
        res.status(400).json({ error: 'Please provide at least one chat message.' });
        return;
      }

      const sanitizedMessages: ChatTurnInput[] = [];
      for (const item of messages.slice(-20)) {
        if (
          typeof item === 'object' &&
          item !== null &&
          ('role' in item) &&
          ('text' in item)
        ) {
          const role = (item as { role: unknown }).role;
          const text = (item as { text: unknown }).text;
          if ((role === 'user' || role === 'model') && typeof text === 'string' && text.trim()) {
            sanitizedMessages.push({ role, text: text.trim().slice(0, 2000) });
          }
        }
      }

      if (sanitizedMessages.length === 0) {
        res.status(400).json({ error: 'No valid messages found in request.' });
        return;
      }

      const sanitizedCatalog: CatalogSummaryItem[] = Array.isArray(catalog)
        ? catalog.slice(0, 30).map((item) => {
            const e = item as Partial<CatalogSummaryItem>;
            return {
              id: String(e.id ?? ''),
              name: String(e.name ?? ''),
              category: String(e.category ?? ''),
              location: String(e.location ?? ''),
              venue: String(e.venue ?? ''),
              eventDate: String(e.eventDate ?? ''),
              showTime: String(e.showTime ?? ''),
              price: Number(e.price ?? 0),
              description: String(e.description ?? '').slice(0, 300),
            };
          })
        : [];

      const validEventIds = new Set(sanitizedCatalog.map((e) => e.id));

      const ai = createGeminiClient();
      const contents = sanitizedMessages.map((m) => ({
        role: m.role,
        parts: [{ text: m.text }],
      }));

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents,
        config: {
          systemInstruction: buildSystemInstruction(sanitizedCatalog),
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              reply: {
                type: Type.STRING,
                description: 'Helpful, concise conversational reply for the BookHub user.',
              },
              recommendedEventIds: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: 'Exact event IDs from the provided BookHub catalog recommended in the reply (0 to 3 items).',
              },
            },
            required: ['reply', 'recommendedEventIds'],
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      let reply = 'I could not generate a response right now. Please try asking again.';
      let recommendedEventIds: string[] = [];

      if (rawText) {
        try {
          const parsed = JSON.parse(rawText) as {
            reply?: unknown;
            recommendedEventIds?: unknown;
          };
          if (typeof parsed.reply === 'string' && parsed.reply.trim()) {
            reply = parsed.reply.trim();
          }
          if (Array.isArray(parsed.recommendedEventIds)) {
            recommendedEventIds = Array.from(
              new Set(
                parsed.recommendedEventIds
                  .map((id) => String(id))
                  .filter((id) => validEventIds.has(id))
              )
            ).slice(0, 3);
          }
        } catch {
          reply = rawText;
        }
      }

      res.json({ reply, recommendedEventIds });
    } catch (err) {
      const errorObj = err as { status?: number; message?: string };
      const status = typeof errorObj?.status === 'number' && errorObj.status >= 400 ? errorObj.status : 500;
      const message =
        errorObj?.message || 'Unable to reach the BookHub recommendation service right now.';
      console.error('[/api/chat] Gemini error:', message);
      res.status(status).json({ error: message });
    }
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BookHub server running at http://0.0.0.0:${PORT}`);
  });
}

startServer();
