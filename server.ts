/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import 'dotenv/config';
import express from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Modality } from '@google/genai';
import { parseDocument } from './backend/document_loader.js';
import { performAdaptiveChunking } from './backend/chunking.js';
import { getEmbedding } from './backend/embeddings.js';
import {
  ALL_DOCUMENTS,
  ALL_CHUNKS,
  addDocument,
  addChunks,
  removeDocument,
  clearAll
} from './backend/retriever.js';
import {
  getOrCreateSession,
  getAllSessions,
  deleteSession,
  generateSessionSummary
} from './backend/memory_manager.js';
import { executeRAG, getDashboardStats } from './backend/rag_pipeline.js';

// Initialize Expression Instance
const app = express();
const PORT = 3000;

// Set high limits for document upload sizes
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));

// Initialize Gemini
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// REST ENDPOINTS

// 1. Health Status check
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    geminiApiKeyActive: !!process.env.GEMINI_API_KEY,
    timestamp: new Date().toISOString()
  });
});

// 2. Documents upload ingestion route
app.post('/api/documents/upload', async (req, res) => {
  try {
    const { name, mimeType, base64 } = req.body;
    if (!name || !mimeType || !base64) {
      return res.status(400).json({ error: 'Missing name, mimeType, or base64 data payload.' });
    }

    console.log(`[Server] Upload request received: "${name}" (${mimeType})`);
    const buffer = Buffer.from(base64, 'base64');
    
    // Ingest and extract text
    const appDoc = await parseDocument(name, buffer, mimeType);
    
    // Process adaptive chunks (parent-child layout)
    const chunks = performAdaptiveChunking(appDoc.id, appDoc.name, appDoc.content);
    
    // Feed vector models to create semantic indexes for matched chunks
    console.log(`[Server] Generating embeddings for ${chunks.length} chunks. Please wait...`);
    for (const chunk of chunks) {
      chunk.embedding = await getEmbedding(chunk.text);
    }

    // Save outputs in memory indices
    addDocument(appDoc);
    addChunks(chunks);

    console.log(`[Server] Successfully ingested "${name}". Total chunks: ${chunks.length}`);
    res.json({
      success: true,
      document: {
        id: appDoc.id,
        name: appDoc.name,
        size: appDoc.size,
        uploadedAt: appDoc.uploadedAt,
        metadata: appDoc.metadata,
      },
      chunkCount: chunks.length
    });
  } catch (err: any) {
    console.error('[Server Ingest Error]', err);
    res.status(500).json({ error: err.message || 'Fatal document ingestion failure.' });
  }
});

// 3. Document retrieval
app.get('/api/documents', (req, res) => {
  const list = Array.from(ALL_DOCUMENTS.values());
  res.json({ documents: list });
});

// 4. Document deletion
app.delete('/api/documents/:id', (req, res) => {
  try {
    const { id } = req.params;
    removeDocument(id);
    res.json({ success: true, message: `Removed document ${id}` });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// 5. Query execution endpoint
app.post('/api/chat/message', async (req, res) => {
  try {
    const { sessionId, messageId, query, documentFilter } = req.body;
    if (!sessionId || !query) {
      return res.status(400).json({ error: 'Missing sessionId or query context.' });
    }

    const uuid = messageId || Math.random().toString(36).substring(2, 11);
    
    // Execute orchestrator
    const result = await executeRAG(sessionId, uuid, query, documentFilter);
    res.json(result);
  } catch (err: any) {
    console.error('[Server Chat Error]', err);
    res.status(500).json({ error: err.message || 'RAG reasoning loop crashed.' });
  }
});

// 6. Conversational memory management list
app.get('/api/chat/sessions', (req, res) => {
  res.json({ sessions: getAllSessions() });
});

// 7. Thread removal
app.delete('/api/chat/sessions/:id', (req, res) => {
  deleteSession(req.params.id);
  res.json({ success: true });
});

// 8. Session Summarization
app.get('/api/chat/sessions/:id/summary', async (req, res) => {
  const session = getOrCreateSession(req.params.id);
  const summary = await generateSessionSummary(session.messages);
  res.json({ summary });
});

// 9. Dashboard statistics aggregated report
app.get('/api/dashboard/stats', (req, res) => {
  const stats = getDashboardStats();
  res.json({
    ...stats,
    totalDocuments: ALL_DOCUMENTS.size,
    totalChunks: ALL_CHUNKS.size,
  });
});

// 10. Gemini-Powered Voice Synthesis (TTS Option)
app.post('/api/tts', async (req, res) => {
  try {
    const { text, voice } = req.body;
    if (!text) {
      return res.status(400).json({ error: 'Missing synthesis text parameter.' });
    }

    if (!process.env.GEMINI_API_KEY) {
      return res.json({ skip: true, message: 'Gemini Key unavailable. Local Speech used.' });
    }

    console.log(`[TTS Server] Synthesizing speech via Gemini model: "${text.substring(0, 40)}..."`);
    const response = await ai.models.generateContent({
      model: 'gemini-3.1-flash-tts-preview',
      contents: [{ parts: [{ text: `Say naturally and clearly: ${text}` }] }],
      config: {
        responseModalities: [Modality.AUDIO],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName: voice || 'Kore' }, // 'Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'
          }
        }
      }
    });

    const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    if (base64Audio) {
      res.json({ success: true, base64: base64Audio });
    } else {
      res.status(500).json({ error: 'Did not return audio segment streams.' });
    }
  } catch (err: any) {
    console.error('[TTS Scribe Error]', err);
    res.status(500).json({ error: err.message || 'Voice compiler synthesis failed.' });
  }
});

// Seed data function to populate on start if vector store is empty for instant visual display
function seedInitialDocuments() {
  const sampleDocName = 'Fictional_Annual_Report_2025.txt';
  const sampleText = `FICTIONAL CORPORATION ENHANCED FINANCIAL AUDIT 2025
Author: Sterling Group Advisory
Published: January 15, 2026

EXECUTIVE OVERVIEW  
Fictional Corp entered 2025 with strong operational acceleration. Total annual revenue climbed to $145.2 Million, representing a 12.4% year-over-year expansion compared to $129.1 Million in 2024. This growth was spurred by substantial uptake of our cloud analytics software, with subscriber growth rising 34% annually.

FINANCIAL REVENUE AND EARNINGS AUDIT
In Q1, Fictional Corp secured $32.1M in revenue, accelerating in Q2 to $35.8M. Q3 saw slight cooling at $34.5M due to supply chain backlogs, while Q4 concluded with an all-time record of $42.8M. Operating margins improved to 21.5% due to automation tooling. Research and development investments of $18.4M were deployed specifically to build our multimodal RAG cognitive systems model.

PRODUCT SEGMENTS ANALYSIS
Fictional Corp operates three hardware/service branches:
1. Enterprise SaaS: Cloud analytics software suite reported $85.5 Million in revenues (comprising 58.9% of overall earnings).
2. Autonomous Robotics systems division reported $38.2 Million.
3. Legacy Computing Consultancy brought in $21.5 Million.

COMPETITIVE ADVANTAGE & THREATS
Our principal competitor, Zenith Solutions, reports $110 Million in revenues with operating margins stagnant at 14%. Our higher automation indices give Fictional Corp an 8% cost multiplier advantage over Zenith, securing superior market consolidation in EMEA.`;

  const docId = 'seed-document-001';
  const doc: any = {
    id: docId,
    name: sampleDocName,
    content: sampleText,
    mimeType: 'text/plain',
    size: sampleText.length,
    uploadedAt: new Date().toISOString(),
    metadata: {
      author: 'Sterling Group Advisory',
      title: 'Fictional Corporation Enhanced Financial Audit 2025',
      pageCount: 1,
      description: 'Sterling Group Fictional Corporation 2025 financial audit containing quarterly revenues, sass software analytics, and competitive vectors against Zenith.',
      isSeeded: true
    }
  };

  const chunks = performAdaptiveChunking(doc.id, doc.name, doc.content);
  addDocument(doc);
  
  // Create mock/calculated embeddings to bypass any immediate startup fetch blocks
  chunks.forEach((chunk, index) => {
    // Generate simple seed embeddings vector arrays
    chunk.embedding = new Array(384).fill(0).map((_, i) => Math.sin(index + i) * Math.cos(index * i));
    // Normalize mock vector
    let sumS = chunk.embedding.reduce((acc, v) => acc + (v * v), 0);
    const mag = Math.sqrt(sumS);
    if (mag > 0) {
      chunk.embedding = chunk.embedding.map(v => v / mag);
    }
  });

  addChunks(chunks);
  console.log(`[RAG Seed] Injected sample financial data document into local vectorstore: ${sampleDocName}`);
}

seedInitialDocuments();

// VITE INTEGRATION SETUPS FOR DEV VS PROD MODE

async function bootstrap() {
  if (process.env.NODE_ENV !== 'production') {
    console.log('[Server] Initializing Vite Development Client middleware...');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    // Serve production bundle
    const distPath = path.resolve(process.cwd(), 'dist');
    console.log(`[Server] Core running in PRODUCTION. Serving static files from: ${distPath}`);
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`===============================================`);
    console.log(`🚀 RAG SERVER BOOTED: http://localhost:${PORT}`);
    console.log(`🌐 Ingress routing linked on interface host 0.0.0.0`);
    console.log(`===============================================`);
  });
}

bootstrap();
