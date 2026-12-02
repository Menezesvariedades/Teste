/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/


import { GoogleGenAI, getClientId } from "../genaiProxy";
import { cleanBase64 } from "../utils";

// Helper to ensure we always get a fresh instance with the latest key
const getAI = () => new GoogleGenAI({ apiKey: "server-side" });

const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

// Helper to create a blank black image for the video start frame
const createBlankImage = (width: number, height: number): string => {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);
  }
  const dataUrl = canvas.toDataURL('image/png');
  return cleanBase64(dataUrl);
};

export const generateStyleSuggestion = async (text: string): Promise<string> => {
  const ai = getAI();
  try {
    const response = await ai.models.generateContent({
      model: 'gemini-3-flash-preview',
      contents: `Generate a single, creative, short (10-15 words) visual art direction description for a cinematic text animation of the word/phrase: "${text}". 
      Focus on material, lighting, and environment. 
      Examples: "Formed by fluffy white clouds in a deep blue sky", "Glowing neon signs reflected in a rainy street", "Carved from ancient stone in a mossy forest".
      Output ONLY the description.`
    });
    return response.text?.trim() || "";
  } catch (e) {
    console.error("Failed to generate style suggestion", e);
    return "";
  }
};

interface TextImageOptions {
  text: string;
  style: string;
  typographyPrompt?: string;
  referenceImage?: string; // Full Data URL
}

export const generateTextImage = async ({ text, style, typographyPrompt, referenceImage }: TextImageOptions): Promise<{ data: string, mimeType: string }> => {
  const ai = getAI();
  const parts: any[] = [];
  
  const typoInstruction = typographyPrompt && typographyPrompt.trim().length > 0 
    ? typographyPrompt 
    : "High-quality, creative typography that perfectly matches the visual environment. Legible and artistic.";

  if (referenceImage) {
    const [mimeTypePart, data] = referenceImage.split(';base64,');
    parts.push({
      inlineData: {
        data: data,
        mimeType: mimeTypePart.replace('data:', '')
      }
    });
    
    parts.push({ 
      text: `Analyze the visual style, color palette, lighting, and textures of this reference image. 
      Create a NEW high-resolution cinematic image featuring the text "${text}" written in the center. 
      Typography Instruction: ${typoInstruction}.
      The text should look like it perfectly belongs in the world of the reference image.
      Additional style instructions: ${style}.` 
    });
  } else {
    parts.push({ 
      text: `A hyper-realistic, cinematic, high-resolution image featuring the text "${text}". 
      Typography Instruction: ${typoInstruction}. 
      Visual Style: ${style}. 
      The typography must be legible, artistic, and centered. Lighting should be dramatic and atmospheric. 8k resolution, detailed texture.` 
    });
  }

  try {
    const response = await ai.models.generateContent({
      model: 'gemini-3-pro-image-preview',
      contents: { parts },
      config: {
        imageConfig: {
          aspectRatio: "16:9",
          imageSize: "1K"
        }
      }
    });

    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) {
        return { 
          data: part.inlineData.data, 
          mimeType: part.inlineData.mimeType || 'image/png' 
        };
      }
    }
    throw new Error("No image generated");
  } catch (error: any) {
    throw error;
  }
};

const pollForVideo = async (operation: any) => {
  const ai = getAI();
  let op = operation;
  const startTime = Date.now();
  const MAX_WAIT_TIME = 240000;
  let pollCount = 0;
  let consecutivePollFailures = 0;
  const maxPolls = 48;

  while (!op.done && pollCount < maxPolls) {
    if (Date.now() - startTime > MAX_WAIT_TIME) {
      throw new Error("Video generation timed out.");
    }
    pollCount++;
    await sleep(5000);
    try {
      op = await ai.operations.getVideosOperation({ operation: op });
      consecutivePollFailures = 0;
    } catch (e) {
      consecutivePollFailures++;
      const msg = e instanceof Error ? e.message : String(e);
      if (/\bstatus (?:400|401|403|404)\b|not found on server/i.test(msg) || consecutivePollFailures >= 3) {
        throw e instanceof Error ? e : new Error("Failed to poll video generation status.");
      }
    }
  }
  if (!op.done) {
    throw new Error("Video generation timed out.");
  }
  return op;
};

const toAbsoluteWebUrl = (pathOrUrl: string): string => {
  try {
    return new URL(pathOrUrl, window.location.origin).toString();
  } catch {
    return pathOrUrl;
  }
};

export const createMediaDownloadLink = async (dataBase64: string, filename: string): Promise<string> => {
  const response = await fetch("/api/share-media", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-client-id": getClientId(),
    },
    body: JSON.stringify({
      dataBase64: cleanBase64(dataBase64),
      filename,
    }),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data?.downloadUrl) {
    throw new Error(data.error || "Failed to generate web download link.");
  }
  return toAbsoluteWebUrl(data.downloadUrl);
};

const fetchVideoBlob = async (uri: string) => {
  const videoResponse = await fetch(uri, { headers: { "x-client-id": getClientId() } });
  if (!videoResponse.ok) {
    throw new Error(`Failed to fetch video content (HTTP ${videoResponse.status})`);
  }
  const blob = await videoResponse.blob();
  return URL.createObjectURL(blob);
};

export interface GeneratedVideoResult {
  videoUrl: string;
  webDownloadUrl: string;
}

export const generateTextVideo = async (
  text: string,
  imageBase64: string,
  imageMimeType: string,
  promptStyle: string
): Promise<GeneratedVideoResult> => {
  const ai = getAI();

  if (!imageBase64) throw new Error("Image generation failed, cannot generate video.");

  const cleanImageBase64 = cleanBase64(imageBase64);

  const maxRevealRetries = 1; 
  for (let i = 0; i <= maxRevealRetries; i++) {
    try {
      const startImage = createBlankImage(1280, 720);
      const revealPrompt = `Cinematic transition. The text "${text}" gradually forms and materializes from darkness. ${promptStyle}. High quality, 8k, smooth motion.`;

      let operation = await ai.models.generateVideos({
        model: 'gemini-omni-1.2-flash',
        prompt: revealPrompt,
        image: {
          imageBytes: startImage,
          mimeType: 'image/png'
        },
        config: {
          numberOfVideos: 1,
          resolution: '720p',
          aspectRatio: '16:9',
          lastFrame: {
            imageBytes: cleanImageBase64,
            mimeType: imageMimeType
          }
        }
      });

      const op = await pollForVideo(operation);
      const videoMeta = op.response?.generatedVideos?.[0]?.video;

      if (!op.error && videoMeta?.uri) {
        const videoUrl = await fetchVideoBlob(videoMeta.uri);
        const webDownloadUrl = videoMeta.publicDownloadUrl
          ? toAbsoluteWebUrl(videoMeta.publicDownloadUrl)
          : toAbsoluteWebUrl(videoMeta.uri);
        return { videoUrl, webDownloadUrl };
      }
      
      if (op.error) {
        if (i < maxRevealRetries) {
          await sleep(3000);
          continue; 
        }
        throw new Error(op.error.message);
      }
    } catch (error: any) {
      if (i === maxRevealRetries) throw error;
      await sleep(3000);
    }
  }

  throw new Error("Unable to generate video.");
};
