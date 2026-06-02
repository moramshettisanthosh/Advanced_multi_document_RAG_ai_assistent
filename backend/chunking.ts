/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { Chunk } from './types.js';

interface ChunkingConfig {
  parentSize: number;      // e.g., 1200 characters
  parentOverlap: number;   // e.g., 200 characters
  childSize: number;       // e.g., 300 characters
  childOverlap: number;    // e.g., 50 characters
}

export function performAdaptiveChunking(
  documentId: string,
  documentName: string,
  content: string,
  config: ChunkingConfig = {
    parentSize: 1200,
    parentOverlap: 250,
    childSize: 300,
    childOverlap: 60,
  }
): Chunk[] {
  const chunks: Chunk[] = [];
  const textLength = content.length;
  if (!textLength) return [];

  let parentIndex = 0;
  let cursor = 0;

  // 1. Create Parent Chunks
  while (cursor < textLength) {
    let end = cursor + config.parentSize;
    if (end > textLength) {
      end = textLength;
    } else {
      // Find a logical boundary like a paragraph or period
      const segment = content.substring(end - 100, end + 50);
      const boundaryIndex = findLogicalSentenceBoundary(segment);
      if (boundaryIndex !== -1) {
        end = (end - 100) + boundaryIndex;
      }
    }

    const parentText = content.substring(cursor, end).trim();
    if (parentText.length > 20) {
      const parentId = `p-${documentId}-${parentIndex}`;
      
      // Save Parent Chunk
      chunks.push({
        id: parentId,
        documentId,
        parentId: null, // parent has no parent
        text: parentText,
        index: parentIndex,
        metadata: {
          source: documentName,
          type: 'parent',
        }
      });

      // 2. Split this Parent into Child Chunks for precise vector matching
      let childIndex = 0;
      let childCursor = 0;
      const parentLength = parentText.length;

      while (childCursor < parentLength) {
        let childEnd = childCursor + config.childSize;
        if (childEnd > parentLength) {
          childEnd = parentLength;
        } else {
          // Adjust child boundary as well
          const childSegment = parentText.substring(childEnd - 40, childEnd + 20);
          const childBoundary = findLogicalSentenceBoundary(childSegment);
          if (childBoundary !== -1) {
            childEnd = (childEnd - 40) + childBoundary;
          }
        }

        const childText = parentText.substring(childCursor, childEnd).trim();
        if (childText.length > 10) {
          const childId = `c-${parentId}-${childIndex}`;
          chunks.push({
            id: childId,
            documentId,
            parentId: parentId, // link to parent!
            text: childText,
            index: childIndex,
            metadata: {
              source: documentName,
              type: 'child',
              parentText: parentText, // embed parent context
            }
          });
          childIndex++;
        }

        childCursor += (config.childSize - config.childOverlap);
        if (childCursor >= parentLength) break;
      }

      parentIndex++;
    }

    cursor += (config.parentSize - config.parentOverlap);
    if (cursor >= textLength) break;
  }

  return chunks;
}

/**
 * Utility to locate appropriate sentence, paragraph boundaries in segment text
 */
function findLogicalSentenceBoundary(segment: string): number {
  // Try paragraph breaks first
  const paraBreak = segment.indexOf('\n\n');
  if (paraBreak !== -1) {
    return paraBreak + 2;
  }

  // Try list or newline boundaries
  const listBreak = segment.indexOf('\n');
  if (listBreak !== -1) {
    return listBreak + 1;
  }

  // Try standard punctuation endings
  const punctuations = ['. ', '? ', '! ', '; '];
  let bestPos = -1;
  
  for (const p of punctuations) {
    const pos = segment.indexOf(p);
    if (pos !== -1 && (bestPos === -1 || pos < bestPos)) {
      bestPos = pos + p.length;
    }
  }

  return bestPos;
}
