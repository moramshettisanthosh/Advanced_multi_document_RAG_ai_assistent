/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { GoogleGenAI } from '@google/genai';
import { ChatMessage, ChatSession } from './types.js';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// Simple memory store for sessions in production
const SESSIONS: Map<string, ChatSession> = new Map();

export function getOrCreateSession(sessionId: string): ChatSession {
  let session = SESSIONS.get(sessionId);
  if (!session) {
    session = {
      id: sessionId,
      title: 'New RAG Session',
      messages: [],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString()
    };
    SESSIONS.set(sessionId, session);
  }
  return session;
}

export function updateSession(session: ChatSession): void {
  session.updatedAt = new Date().toISOString();
  // Generate title from first user query if generic
  if (session.title === 'New RAG Session' && session.messages.length > 0) {
    const firstUserMsg = session.messages.find(m => m.role === 'user');
    if (firstUserMsg) {
      session.title = firstUserMsg.content.substring(0, 35).trim() + (firstUserMsg.content.length > 35 ? '...' : '');
    }
  }
  SESSIONS.set(session.id, session);
}

export function getAllSessions(): ChatSession[] {
  return Array.from(SESSIONS.values()).sort(
    (a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime()
  );
}

export function deleteSession(sessionId: string): void {
  SESSIONS.delete(sessionId);
}

/**
 * Memory-Aware Query Rewriting
 * Rewrites a shortcut follow-up statement such as "how about last year's revenue?"
 * using the chat context to be fully self-contained:
 * "What was [Original Doc Subject] revenue in 2024?"
 */
export async function rewriteQuery(
  currentQuery: string,
  history: ChatMessage[]
): Promise<string> {
  const userMessages = history.filter(m => m.role === 'user');
  if (userMessages.length === 0) {
    return currentQuery;
  }

  // Only consider the last 4 turns to avoid bloating
  const recentHistory = history.slice(-6);

  if (process.env.GEMINI_API_KEY) {
    try {
      const historyStr = recentHistory
        .map(m => `${m.role.toUpperCase()}: ${m.content}`)
        .join('\n');

      const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: `Given the following conversation history and a follow-up query, rewrite the follow-up query to be a standalone, search-friendly query that contains all necessary context from prior turns.

CONVERSATION HISTORY:
${historyStr}

FOLLOW-UP QUERY:
"${currentQuery}"

Your response MUST ONLY be the single rewritten standalone search query. Do not add explanations, JSON brackets, or markdown formatting.`,
      });

      const rewritten = response.text?.trim();
      if (rewritten && rewritten.length > 0) {
        console.log(`[Query Rewriter] Rewrote: "${currentQuery}" -> "${rewritten}"`);
        return rewritten;
      }
    } catch (err) {
      console.error('Failed to rewrite query via Gemini, falling back:', err);
    }
  }

  // Fallback: Accumulate nouns/key-phrases from recent history
  const keywords = new Set<string>();
  const wordsInCurrent = currentQuery.toLowerCase().split(/\s+/);

  // Extract capital words/subjects from last user message that aren't in current
  const lastUser = userMessages[userMessages.length - 1];
  if (lastUser && lastUser.content !== currentQuery) {
    const parts = lastUser.content.split(/\s+/);
    parts.forEach(p => {
      // Basic heuristic for nouns/important terms (words > 4 letters, capitalized or distinct)
      if (p.length > 4 && !wordsInCurrent.includes(p.toLowerCase())) {
        keywords.add(p);
      }
    });
  }

  if (keywords.size > 0) {
    return `${currentQuery} (${Array.from(keywords).slice(0, 3).join(' ')})`;
  }

  return currentQuery;
}

/**
 * Creates summaries of the session to display in details panel
 */
export async function generateSessionSummary(messages: ChatMessage[]): Promise<string> {
  if (messages.length === 0) return "No conversation history.";
  
  if (process.env.GEMINI_API_KEY) {
    try {
      const activeText = messages.slice(-10).map(m => `${m.role}: ${m.content}`).join('\n');
      const response = await ai.models.generateContent({
        model: 'gemini-3.5-flash',
        contents: `Summarize the topics, key queries, and answers of this active conversation in 2-3 concise bullet points:\n\n${activeText}`,
      });
      return response.text || "Conversational summary pending.";
    } catch (e) {
      return "Unable to compile live summary.";
    }
  }
  return "Set your Gemini API Key in secrets to unlock dynamic session summaries.";
}
