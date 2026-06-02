/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import * as pdfImport from 'pdf-parse';
import mammoth from 'mammoth';
import { AppDocument } from './types.js';
import { GoogleGenAI } from '@google/genai';

const pdf = (pdfImport as any).default || pdfImport;

// Initialize Gemini for OCR fallbacks if needed
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

export async function parseDocument(
  fileName: string,
  buffer: Buffer,
  mimeType: string
): Promise<AppDocument> {
  const id = Math.random().toString(36).substring(2, 11);
  const size = buffer.length;
  let content = '';
  const metadata: any = {
    title: fileName,
    pageCount: 1,
  };

  try {
    // 1. Handling Images (Mime includes image/) - Leverage Gemini API for Multimodal OCR
    if (mimeType.startsWith('image/')) {
      metadata.description = "Multimodal Scanned Image (OCR Handled via Gemini)";
      metadata.isOCR = true;

      if (process.env.GEMINI_API_KEY) {
        const base64Data = buffer.toString('base64');
        const response = await ai.models.generateContent({
          model: 'gemini-3.5-flash',
          contents: [
            {
              inlineData: {
                data: base64Data,
                mimeType: mimeType,
              }
            },
            {
              text: "Strictly transcribe all text layout from this document. Preserve headings, tabular data, and lists where possible. Do not add commentaries."
            }
          ]
        });
        content = response.text || '';
        if (!content) {
          content = "OCR failed to return text content from the image.";
        }
      } else {
        content = `[OCR Simulation] Scanned document uploaded. Set up GEMINI_API_KEY in Settings > Secrets to transcribe text via Multimodal OCR. Size: ${(size / 1024).toFixed(1)} KB.`;
      }
    }
    // 2. Handling PDFs
    else if (mimeType === 'application/pdf') {
      try {
        const parsedPdf = await pdf(buffer);
        content = parsedPdf.text;
        metadata.pageCount = parsedPdf.numpages || 1;
        if (parsedPdf.info) {
          metadata.author = parsedPdf.info.Author || undefined;
          metadata.title = parsedPdf.info.Title || fileName;
        }

        // Handle scanned PDFs which return zero or extremely sparse characters (less than 50)
        if (content.trim().length < 50 && process.env.GEMINI_API_KEY) {
          metadata.isOCR = true;
          metadata.description = "Empty PDF detected - Scanned Document OCR processed";
          
          // PDF is scanned. Let's send a preview page/snapshot to Gemini for OCR
          // We utilize the base64 of the PDF itself! Gemini 3.5 Flash natively accepts PDF files as inlineData input!
          const base64Data = buffer.toString('base64');
          const response = await ai.models.generateContent({
            model: 'gemini-3.5-flash',
            contents: [
              {
                inlineData: {
                  data: base64Data,
                  mimeType: 'application/pdf',
                }
              },
              {
                text: "Analyze and extract all text and structured table data from this PDF file. Do not summarize or add meta-commentaries. Just transcribe."
              }
            ]
          });
          content = response.text || '';
        }
      } catch (pdfErr: any) {
        console.error('pdf-parse failed, falling back to simple extraction or OCR', pdfErr);
        content = buffer.toString('utf-8');
      }
    }
    // 3. Handling Word Docs
    else if (
      mimeType === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' ||
      fileName.endsWith('.docx')
    ) {
      const result = await mammoth.extractRawText({ buffer });
      content = result.value;
      if (result.messages && result.messages.length > 0) {
        metadata.parseWarning = result.messages.map(m => m.message).join(' | ');
      }
    }
    // 4. Case-by-case text/CSV/JSON/markdown
    else if (
      mimeType === 'text/plain' ||
      mimeType === 'text/csv' ||
      mimeType === 'application/json' ||
      mimeType === 'text/markdown' ||
      fileName.endsWith('.csv') ||
      fileName.endsWith('.json') ||
      fileName.endsWith('.txt') ||
      fileName.endsWith('.md')
    ) {
      content = buffer.toString('utf-8');

      if (fileName.endsWith('.json')) {
        try {
          const parsed = JSON.parse(content);
          content = JSON.stringify(parsed, null, 2);
          metadata.isJSON = true;
        } catch (e) {
          // Keep as string
        }
      } else if (fileName.endsWith('.csv')) {
        metadata.isCSV = true;
      }
    } else {
      // Default fallback
      content = buffer.toString('utf-8');
      metadata.description = 'Fallback general file content';
    }
  } catch (err: any) {
    console.error('Error parsing document:', err);
    content = `[Parse Error] Failed to parse content from file "${fileName}". Error: ${err.message}`;
  }

  // Pre-summarize or set preview description
  if (!metadata.description) {
    const cleanSample = content.replace(/\s+/g, ' ').substring(0, 150).trim();
    metadata.description = cleanSample ? cleanSample + '...' : 'Empty document';
  }

  return {
    id,
    name: fileName,
    content,
    mimeType,
    size,
    uploadedAt: new Date().toISOString(),
    metadata,
  };
}
