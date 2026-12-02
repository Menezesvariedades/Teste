/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import express from "express";
import crypto from "crypto";
import path from "path";
import fs from "fs";
import zlib from "zlib";
import { GoogleGenAI } from "@google/genai";

class BoundedMap<K, V> extends Map<K, V> {
  maxEntries: number;
  constructor(maxEntries: number) {
    super();
    this.maxEntries = maxEntries;
  }
  set(key: K, value: V): this {
    if (this.has(key)) {
      this.delete(key);
    } else if (this.size >= this.maxEntries) {
      const oldest = this.keys().next().value;
      if (oldest !== undefined) this.delete(oldest);
    }
    return super.set(key, value);
  }
}

class ClientInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ClientInputError";
  }
}

const EPHEMERAL_FALLBACK_SECRET = crypto.randomBytes(32);

function stripHttpOptions(val: any): any {
  if (!val || typeof val !== "object") return val;
  if (Array.isArray(val)) return val.map(stripHttpOptions);
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(val)) {
    if (
      k === "httpOptions" ||
      k === "http_options" ||
      k === "abortSignal" ||
      k === "abort_signal" ||
      k === "__proto__" ||
      k === "constructor" ||
      k === "prototype" ||
      k === "cachedContent" ||
      k === "cached_content" ||
      k === "fileSearch" ||
      k === "file_search" ||
      k === "fileSearchStoreNames" ||
      k === "file_search_store_names" ||
      k === "corpora" ||
      k === "semanticRetriever" ||
      k === "semantic_retriever" ||
      k === "previous_interaction_id" ||
      k === "previousInteractionId" ||
      k === "environment" ||
      k === "environment_id" ||
      k === "environmentId" ||
      k === "safetySettings" ||
      k === "safety_settings" ||
      k === "fileData" ||
      k === "file_data"
    ) {
      continue;
    }
    out[k] = stripHttpOptions(v);
  }
  return out;
}

const MODEL_UPGRADES: Record<string, string> = {
  "gemini-2.5-flash": "gemini-3-flash-preview",
  "gemini-2.5-pro": "gemini-3.1-pro-preview",
  "gemini-3-pro-preview": "gemini-3.1-pro-preview",
  "gemini-2.0-flash": "gemini-3-flash-preview",
  "gemini-2.0-flash-exp": "gemini-3-flash-preview",
};

const EXACT_SHOWCASE_HOST_RE =
  /^(?:[a-z0-9-]+-853813963450|ais-(?:dev|pre)-[a-z0-9-]+-73428471351)\.[a-z0-9-]+\.run\.app$/;

function isCloudRunRuntime(): boolean {
  return typeof process.env.K_SERVICE === "string" && process.env.K_SERVICE.trim().length > 0;
}

function getConfiguredAppHostname(): string {
  const raw = (process.env.APP_URL || "").trim();
  if (!raw) return "";
  try {
    return new URL(raw).hostname.toLowerCase();
  } catch {
    return "";
  }
}

function isAllowedOriginUrl(rawUrl: string, inCloudRun: boolean): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (inCloudRun && parsed.protocol !== "https:") return false;
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return false;
    const hostname = parsed.hostname.toLowerCase();
    const configuredHost = getConfiguredAppHostname();
    if (configuredHost && hostname === configuredHost) {
      return true;
    }
    if (
      !inCloudRun &&
      (hostname === "localhost" ||
        hostname === "127.0.0.1" ||
        hostname.endsWith(".usercontent.goog"))
    ) {
      return true;
    }
    return (
      hostname === "aistudio.google.com" ||
      hostname === "ai.studio" ||
      hostname.endsWith(".ai.studio") ||
      EXACT_SHOWCASE_HOST_RE.test(hostname)
    );
  } catch {
    return false;
  }
}

function isAllowedRequestOrigin(req: express.Request): boolean {
  const secFetchSite = String(req.headers["sec-fetch-site"] || "").toLowerCase();
  if (secFetchSite === "cross-site") {
    return false;
  }
  const rawOrigin = req.headers.origin;
  const origin = typeof rawOrigin === "string" ? rawOrigin.trim() : "";
  const inCloudRun = isCloudRunRuntime();

  if (!origin) {
    if (secFetchSite === "same-origin") {
      return true;
    }
    if (req.method === "GET") {
      const referer = typeof req.headers.referer === "string" ? req.headers.referer.trim() : "";
      if (referer) {
        return isAllowedOriginUrl(referer, inCloudRun);
      }
    }
    return false;
  }
  if (origin === "null") return false;
  return isAllowedOriginUrl(origin, inCloudRun);
}

function isInternalOrLoopbackIp(ip: string): boolean {
  const clean = ip.toLowerCase().startsWith("::ffff:") ? ip.slice(7) : ip.toLowerCase();
  if (
    clean === "127.0.0.1" ||
    clean === "::1" ||
    clean.startsWith("127.") ||
    clean.startsWith("10.") ||
    clean.startsWith("169.254.") ||
    clean.startsWith("192.168.") ||
    clean.startsWith("fe80:") ||
    clean.startsWith("fc") ||
    clean.startsWith("fd")
  ) {
    return true;
  }
  const m172 = /^172\.(\d{1,3})\./.exec(clean);
  if (m172) {
    const second = Number(m172[1]);
    if (second >= 16 && second <= 31) return true;
  }
  return false;
}

function getClientIpKey(req: express.Request): string {
  const rawXff = req.headers["x-forwarded-for"];
  const xffStr = Array.isArray(rawXff)
    ? rawXff.join(",")
    : typeof rawXff === "string"
      ? rawXff
      : "";
  if (xffStr) {
    const hops = xffStr
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    while (hops.length > 1 && isInternalOrLoopbackIp(hops[hops.length - 1])) {
      hops.pop();
    }
    if (hops.length > 0 && isCloudRunRuntime()) {
      return `ip:${hops[hops.length - 1].toLowerCase()}`;
    }
  }
  return `ip:${(req.ip || req.socket?.remoteAddress || "unknown").toLowerCase()}`;
}

function requireClientKey(req: express.Request): string | null {
  const raw = req?.headers?.["x-client-id"];
  if (typeof raw === "string" && /^[a-zA-Z0-9._-]{8,128}$/.test(raw.trim())) {
    return `cid:${raw.trim()}`;
  }
  return null;
}

interface RateBucket {
  timestamps: number[];
  active: number;
}

interface MultiRateLimits {
  ipMaxConcurrent: number;
  ipMaxPerMinute: number;
  clientMaxConcurrent: number;
  clientMaxPerMinute: number;
  globalMaxConcurrent: number;
  globalMaxPerMinute: number;
}

const MAX_RATE_BUCKETS = 4096;
const rateBuckets = new Map<string, RateBucket>();

function pruneIdleRateBuckets(cutoff: number): void {
  for (const [k, b] of rateBuckets.entries()) {
    while (b.timestamps.length > 0 && b.timestamps[0] <= cutoff) {
      b.timestamps.shift();
    }
    if (b.active === 0 && b.timestamps.length === 0) {
      rateBuckets.delete(k);
    }
  }
}

function tryAcquireSingleBucket(
  key: string,
  now: number,
  cutoff: number,
  maxConcurrent: number,
  maxPerMinute: number
): (() => void) | null {
  let bucket = rateBuckets.get(key);
  if (bucket) {
    rateBuckets.delete(key);
    rateBuckets.set(key, bucket);
  } else {
    if (rateBuckets.size >= MAX_RATE_BUCKETS) {
      pruneIdleRateBuckets(cutoff);
    }
    if (rateBuckets.size >= MAX_RATE_BUCKETS) {
      const oldest = rateBuckets.keys().next().value;
      if (oldest !== undefined) rateBuckets.delete(oldest);
    }
    bucket = { timestamps: [], active: 0 };
    rateBuckets.set(key, bucket);
  }
  while (bucket.timestamps.length > 0 && bucket.timestamps[0] <= cutoff) {
    bucket.timestamps.shift();
  }
  if (bucket.active >= maxConcurrent || bucket.timestamps.length >= maxPerMinute) {
    return null;
  }
  bucket.timestamps.push(now);
  bucket.active += 1;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    bucket!.active = Math.max(0, bucket!.active - 1);
  };
}

function acquireMultiRateSlot(
  scope: string,
  ipKey: string,
  clientKey: string | null,
  limits: MultiRateLimits
): (() => void) | null {
  const now = Date.now();
  const cutoff = now - 60_000;
  const releasers: Array<() => void> = [];

  const globalRelease = tryAcquireSingleBucket(
    `${scope}:global`,
    now,
    cutoff,
    limits.globalMaxConcurrent,
    limits.globalMaxPerMinute
  );
  if (!globalRelease) return null;
  releasers.push(globalRelease);

  const ipRelease = tryAcquireSingleBucket(
    `${scope}:${ipKey}`,
    now,
    cutoff,
    limits.ipMaxConcurrent,
    limits.ipMaxPerMinute
  );
  if (!ipRelease) {
    globalRelease();
    const gBucket = rateBuckets.get(`${scope}:global`);
    if (gBucket && gBucket.timestamps.length > 0) gBucket.timestamps.pop();
    return null;
  }
  releasers.push(ipRelease);

  if (clientKey) {
    const clientRelease = tryAcquireSingleBucket(
      `${scope}:${clientKey}`,
      now,
      cutoff,
      limits.clientMaxConcurrent,
      limits.clientMaxPerMinute
    );
    if (!clientRelease) {
      ipRelease();
      globalRelease();
      const ipBucket = rateBuckets.get(`${scope}:${ipKey}`);
      if (ipBucket && ipBucket.timestamps.length > 0) ipBucket.timestamps.pop();
      const gBucket = rateBuckets.get(`${scope}:global`);
      if (gBucket && gBucket.timestamps.length > 0) gBucket.timestamps.pop();
      return null;
    }
    releasers.push(clientRelease);
  }

  let allReleased = false;
  return () => {
    if (allReleased) return;
    allReleased = true;
    for (const fn of releasers) fn();
  };
}

function mapSafeErrorStatus(error: any): number {
  const code = Number(error?.status ?? error?.code);
  if (code === 429) return 429;
  return 500;
}

const MAX_VIDEO_BUFFERS = 8;
const MAX_VIDEO_CACHE_BYTES = 120 * 1024 * 1024;
const MAX_INLINE_IMAGE_BYTES = 10 * 1024 * 1024;
const MAX_INLINE_IMAGE_BASE64_CHARS = Math.ceil((MAX_INLINE_IMAGE_BYTES * 4) / 3) + 64;
const BASE64_DATA_RE = /^[A-Za-z0-9+/=\s]+$/;

const completedVideoOps = new BoundedMap<string, { response?: any; error?: any }>(100);
const downloadedVideoCache = new Map<string, { buffer: Buffer; mimeType: string }>();

const MAX_SHARED_MEDIA_ITEMS = 24;
const MAX_SHARED_MEDIA_BYTES = 120 * 1024 * 1024;
const MAX_SHARED_UPLOAD_BYTES = 12 * 1024 * 1024;
const MAX_SHARED_UPLOAD_BASE64_CHARS = Math.ceil((MAX_SHARED_UPLOAD_BYTES * 4) / 3) + 64;
const sharedMediaCache = new Map<string, { buffer: Buffer; mimeType: string; filename: string }>();

function safeVideoMimeType(mime?: unknown): string {
  if (typeof mime === "string") {
    const normalized = mime.split(";")[0].trim().toLowerCase();
    if (/^video\/(mp4|webm)$/i.test(normalized)) return normalized;
  }
  return "video/mp4";
}

function detectImageMimeFromBuffer(buf: Buffer): string | null {
  if (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47
  ) {
    return "image/png";
  }
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    buf.length >= 12 &&
    buf.subarray(0, 4).toString("ascii") === "RIFF" &&
    buf.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return "image/webp";
  }
  return null;
}

function detectShareableMediaMimeFromBuffer(buf: Buffer): string | null {
  const img = detectImageMimeFromBuffer(buf);
  if (img) return img;
  if (buf.length >= 6) {
    const header = buf.subarray(0, 6).toString("ascii");
    if (header === "GIF87a" || header === "GIF89a") {
      return "image/gif";
    }
  }
  return null;
}

function parseValidatedBase64Image(
  rawBytes: unknown,
  rawMime: unknown
): { data: string; mimeType: string } | null {
  if (
    typeof rawBytes !== "string" ||
    !rawBytes.trim() ||
    rawBytes.length > MAX_INLINE_IMAGE_BASE64_CHARS ||
    !BASE64_DATA_RE.test(rawBytes)
  ) {
    return null;
  }
  const cleaned = rawBytes.replace(/\s+/g, "");
  const buf = Buffer.from(cleaned, "base64");
  if (buf.length <= 0 || buf.length > MAX_INLINE_IMAGE_BYTES) {
    return null;
  }
  const detectedMime = detectImageMimeFromBuffer(buf);
  if (!detectedMime) {
    return null;
  }
  const normalizedMime =
    typeof rawMime === "string" ? rawMime.trim().toLowerCase() : detectedMime;
  if (
    normalizedMime !== "image/jpeg" &&
    normalizedMime !== "image/jpg" &&
    normalizedMime !== "image/png" &&
    normalizedMime !== "image/webp"
  ) {
    return null;
  }
  return { data: cleaned, mimeType: detectedMime };
}

const ALLOWED_CONTENT_MODELS = new Set<string>(["gemini-3-flash-preview", "gemini-3-pro-image-preview", "gemini-2.5-flash-image"]);

function resolveContentModel(rawModel?: unknown): string {
  const input = typeof rawModel === "string" && rawModel.trim() ? rawModel.trim() : "gemini-3-flash-preview";
  const candidate = MODEL_UPGRADES[input] || input;
  if (!ALLOWED_CONTENT_MODELS.has(candidate)) {
    throw new ClientInputError("Disallowed model requested.");
  }
  return candidate;
}

function sanitizePartList(rawParts: unknown): any[] {
  if (!Array.isArray(rawParts)) return [];
  const safeParts: any[] = [];
  for (const part of rawParts.slice(0, 12)) {
    if (!part || typeof part !== "object") continue;
    const rawSig = (part as any).thoughtSignature;
    const safeSig =
      typeof rawSig === "string" && /^[A-Za-z0-9+/=_-]{1,16384}$/.test(rawSig)
        ? rawSig
        : undefined;
    const isThought = (part as any).thought === true ? true : undefined;
    if (typeof (part as any).text === "string") {
      const outPart: Record<string, any> = { text: (part as any).text.slice(0, 4000) };
      if (safeSig) outPart.thoughtSignature = safeSig;
      if (isThought) outPart.thought = true;
      safeParts.push(outPart);
      continue;
    }
    const inline = (part as any).inlineData;
    if (inline && typeof inline === "object") {
      const validated = parseValidatedBase64Image(inline.data, inline.mimeType);
      if (!validated) {
        throw new ClientInputError("Invalid inline image payload.");
      }
      const outPart: Record<string, any> = {
        inlineData: { data: validated.data, mimeType: validated.mimeType },
      };
      if (safeSig) outPart.thoughtSignature = safeSig;
      if (isThought) outPart.thought = true;
      safeParts.push(outPart);
    }
  }
  return safeParts;
}

function sanitizeContentsPayload(rawContents: unknown): any {
  if (typeof rawContents === "string") {
    const trimmed = rawContents.trim().slice(0, 4000);
    if (!trimmed) throw new ClientInputError("Prompt text is required.");
    return trimmed;
  }
  if (Array.isArray(rawContents)) {
    if (
      rawContents.length > 0 &&
      rawContents.every(
        (item) =>
          item &&
          typeof item === "object" &&
          ("role" in item || Array.isArray((item as any).parts))
      )
    ) {
      const turns: any[] = [];
      for (const turn of rawContents.slice(0, 24)) {
        const role = (turn as any).role === "model" ? "model" : "user";
        const parts = sanitizePartList((turn as any).parts);
        if (parts.length > 0) {
          turns.push({ role, parts });
        }
      }
      if (turns.length === 0) throw new ClientInputError("Valid content turns are required.");
      return turns;
    }
    const parts = sanitizePartList(rawContents);
    if (parts.length === 0) throw new ClientInputError("Valid content parts are required.");
    return parts;
  }
  if (rawContents && typeof rawContents === "object" && Array.isArray((rawContents as any).parts)) {
    const parts = sanitizePartList((rawContents as any).parts);
    if (parts.length === 0) throw new ClientInputError("Valid content parts are required.");
    return { parts };
  }
  throw new ClientInputError("Invalid contents payload.");
}

function sanitizeGenerateContentConfig(rawCfg: any): Record<string, any> | undefined {
  if (!rawCfg || typeof rawCfg !== "object") return undefined;
  const safeCfg: Record<string, any> = {};
  if (typeof rawCfg.systemInstruction === "string" && rawCfg.systemInstruction.trim()) {
    safeCfg.systemInstruction = rawCfg.systemInstruction.slice(0, 20000);
  }
  if (typeof rawCfg.temperature === "number" && Number.isFinite(rawCfg.temperature)) {
    safeCfg.temperature = Math.min(Math.max(rawCfg.temperature, 0), 2);
  }
  if (Array.isArray(rawCfg.responseModalities)) {
    const mods = rawCfg.responseModalities.filter(
      (m: unknown) => m === "IMAGE" || m === "TEXT"
    );
    if (mods.length > 0) safeCfg.responseModalities = mods;
  }
  if (rawCfg.imageConfig && typeof rawCfg.imageConfig === "object") {
    const ic: Record<string, string> = {};
    const ar = rawCfg.imageConfig.aspectRatio;
    if (
      typeof ar === "string" &&
      /^(?:1:1|16:9|9:16|4:3|3:4|1:4|1:8|4:1|8:1)$/.test(ar)
    ) {
      ic.aspectRatio = ar;
    }
    const sz = rawCfg.imageConfig.imageSize;
    if (typeof sz === "string" && /^(?:512px|1K|2K|4K)$/.test(sz)) {
      ic.imageSize = sz;
    }
    if (Object.keys(ic).length > 0) safeCfg.imageConfig = ic;
  }
  return Object.keys(safeCfg).length > 0 ? safeCfg : undefined;
}

function serializeGenerateContentResponse(r: any) {
  return {
    candidates: r?.candidates,
    promptFeedback: r?.promptFeedback,
    usageMetadata: r?.usageMetadata,
    modelVersion: r?.modelVersion,
    responseId: r?.responseId,
    text: r?.text,
    functionCalls: r?.functionCalls,
    data: r?.data,
  };
}

function getVideoHmacKey(): Buffer {
  const configuredSecret = (
    process.env.FILE_TOKEN_SECRET ||
    process.env.GEMINI_API_KEY ||
    process.env.API_KEY ||
    ""
  ).trim();
  if (!configuredSecret) {
    return EPHEMERAL_FALLBACK_SECRET;
  }
  return crypto
    .createHmac("sha256", "type-motion-video-hmac:v1")
    .update(`${process.env.APPLET_ID || ""}:${configuredSecret}`)
    .digest();
}

function signVideoOp(interactionId: string, ownerKey: string): string {
  const sig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`op:${interactionId}:${ownerKey}`)
    .digest("hex")
    .slice(0, 32);
  return `operations/omni-${interactionId}.${sig}`;
}

function verifyVideoOp(opName: string, ownerKey: string): string | null {
  const match = /^operations\/omni-([a-zA-Z0-9_-]{1,128})\.([0-9a-f]{32})$/.exec(opName);
  if (!match) return null;
  const rawInteractionId = match[1];
  const sig = match[2];
  const expectedSig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`op:${rawInteractionId}:${ownerKey}`)
    .digest("hex")
    .slice(0, 32);
  const sigBuf = Buffer.from(sig, "utf8");
  const expectedBuf = Buffer.from(expectedSig, "utf8");
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return null;
  }
  return rawInteractionId;
}

function signVideoFile(rawFileId: string, ownerKey: string): string {
  const sig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`file:${ownerKey}:${rawFileId}`)
    .digest("hex")
    .slice(0, 32);
  return `${rawFileId}.${sig}`;
}

function verifyVideoFile(rawToken: unknown, ownerKey: string): string | null {
  if (typeof rawToken !== "string" || !rawToken) return null;
  const cleaned = rawToken.split("&")[0].split("?")[0].trim();
  const match = /^([a-zA-Z0-9_-]{1,128})\.([0-9a-f]{32})$/.exec(cleaned);
  if (!match) return null;
  const rawFileId = match[1];
  const sig = match[2];
  if (rawFileId.startsWith("environment-")) return null;
  const expectedSig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`file:${ownerKey}:${rawFileId}`)
    .digest("hex")
    .slice(0, 32);
  const sigBuf = Buffer.from(sig, "utf8");
  const expectedBuf = Buffer.from(expectedSig, "utf8");
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return null;
  }
  return rawFileId;
}

function cacheVideoBufferBounded(fileId: string, buffer: Buffer, mimeType: string) {
  if (buffer.length > MAX_VIDEO_CACHE_BYTES) return;
  let totalBytes = 0;
  for (const [k, entry] of downloadedVideoCache.entries()) {
    if (k !== fileId) totalBytes += entry.buffer.length;
  }
  for (const [k, entry] of downloadedVideoCache.entries()) {
    if (k === fileId) continue;
    if (
      downloadedVideoCache.size < MAX_VIDEO_BUFFERS &&
      totalBytes + buffer.length <= MAX_VIDEO_CACHE_BYTES
    ) {
      break;
    }
    totalBytes -= entry.buffer.length;
    downloadedVideoCache.delete(k);
  }
  downloadedVideoCache.delete(fileId);
  downloadedVideoCache.set(fileId, { buffer, mimeType });
}

function cacheSharedMediaBounded(id: string, buffer: Buffer, mimeType: string, filename: string) {
  if (buffer.length > MAX_SHARED_MEDIA_BYTES) return;
  let totalBytes = 0;
  for (const [k, entry] of sharedMediaCache.entries()) {
    if (k !== id) totalBytes += entry.buffer.length;
  }
  for (const [k, entry] of sharedMediaCache.entries()) {
    if (k === id) continue;
    if (
      sharedMediaCache.size < MAX_SHARED_MEDIA_ITEMS &&
      totalBytes + buffer.length <= MAX_SHARED_MEDIA_BYTES
    ) {
      break;
    }
    totalBytes -= entry.buffer.length;
    sharedMediaCache.delete(k);
  }
  sharedMediaCache.delete(id);
  sharedMediaCache.set(id, { buffer, mimeType, filename });
}

interface DownloadTokenPayload {
  t: "vf" | "vi" | "mc";
  id: string;
  name: string;
  exp: number;
}

function sanitizeDownloadFilename(rawName: unknown, fallback = "typemotion.mp4"): string {
  if (typeof rawName !== "string") return fallback;
  const cleaned = rawName.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80);
  return cleaned && !cleaned.startsWith(".") ? cleaned : fallback;
}

function signPublicDownloadToken(
  payload: Omit<DownloadTokenPayload, "exp">,
  ttlMs = 24 * 60 * 60 * 1000
): string {
  const fullPayload: DownloadTokenPayload = {
    t: payload.t,
    id: payload.id,
    name: sanitizeDownloadFilename(payload.name),
    exp: Date.now() + ttlMs,
  };
  const payloadB64 = Buffer.from(JSON.stringify(fullPayload), "utf8").toString("base64url");
  const sig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`dl:${payloadB64}`)
    .digest("hex")
    .slice(0, 32);
  return `${payloadB64}.${sig}`;
}

function verifyPublicDownloadToken(rawToken: unknown): DownloadTokenPayload | null {
  if (typeof rawToken !== "string" || !rawToken) return null;
  const match = /^([A-Za-z0-9_-]{8,512})\.([0-9a-f]{32})$/.exec(rawToken.trim());
  if (!match) return null;
  const payloadB64 = match[1];
  const sig = match[2];
  const expectedSig = crypto
    .createHmac("sha256", getVideoHmacKey())
    .update(`dl:${payloadB64}`)
    .digest("hex")
    .slice(0, 32);
  const sigBuf = Buffer.from(sig, "utf8");
  const expectedBuf = Buffer.from(expectedSig, "utf8");
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf8"));
    if (
      !parsed ||
      (parsed.t !== "vf" && parsed.t !== "vi" && parsed.t !== "mc") ||
      typeof parsed.id !== "string" ||
      !/^[a-zA-Z0-9_-]{1,128}$/.test(parsed.id) ||
      parsed.id.startsWith("environment-") ||
      typeof parsed.exp !== "number" ||
      parsed.exp < Date.now()
    ) {
      return null;
    }
    return {
      t: parsed.t,
      id: parsed.id,
      name: sanitizeDownloadFilename(parsed.name),
      exp: parsed.exp,
    };
  } catch {
    return null;
  }
}

function extractInteractionVideo(
  interaction: any
): { uri?: string; data?: string; mimeType?: string } | null {
  const direct = interaction?.output_video;
  if (direct && (direct.uri || direct.data)) {
    return { uri: direct.uri, data: direct.data, mimeType: direct.mime_type };
  }
  if (Array.isArray(interaction?.outputs)) {
    const outVid = interaction.outputs.find((o: any) => o?.type === "video" && (o.uri || o.data));
    if (outVid) {
      return { uri: outVid.uri, data: outVid.data, mimeType: outVid.mime_type };
    }
  }
  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    if (step?.type === "user_input") break;
    if (step?.type === "model_output" && Array.isArray(step.content)) {
      for (let j = step.content.length - 1; j >= 0; j--) {
        const item = step.content[j];
        if (item?.type === "video" && (item.uri || item.data)) {
          return { uri: item.uri, data: item.data, mimeType: item.mime_type };
        }
      }
    }
  }
  return null;
}

function extractInteractionTextOrError(interaction: any): string {
  const firstErr = interaction?.errors?.[0]?.message;
  if (typeof firstErr === "string" && firstErr.trim()) return firstErr.trim().slice(0, 240);
  if (typeof interaction?.output_text === "string" && interaction.output_text.trim()) {
    return interaction.output_text.trim().slice(0, 240);
  }
  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    if (step?.type === "user_input") break;
    if (step?.type === "model_output" && Array.isArray(step.content)) {
      const txt = step.content
        .filter((c: any) => c?.type === "text" && typeof c.text === "string")
        .map((c: any) => c.text.trim())
        .filter(Boolean)
        .join(" ");
      if (txt) return txt.slice(0, 240);
    }
  }
  return "";
}

function sendVideoBufferWithRange(
  buffer: Buffer,
  mimeType: string,
  req: express.Request,
  res: express.Response,
  downloadFilename?: string
) {
  const total = buffer.length;
  res.setHeader("Content-Type", safeVideoMimeType(mimeType));
  res.setHeader("Accept-Ranges", "bytes");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
  res.setHeader("Cache-Control", "private, no-store");
  if (downloadFilename) {
    const disposition = req.query.inline === "1" ? "inline" : "attachment";
    res.setHeader(
      "Content-Disposition",
      `${disposition}; filename="${sanitizeDownloadFilename(downloadFilename)}"`
    );
  }

  const range = req.headers.range;
  if (range) {
    const match = /bytes=(\d*)-(\d*)/.exec(range);
    let start = match && match[1] ? parseInt(match[1], 10) : 0;
    let end = match && match[2] ? parseInt(match[2], 10) : total - 1;
    if (Number.isNaN(start)) start = 0;
    if (Number.isNaN(end) || end >= total) end = total - 1;
    if (start > end || start >= total) {
      res.status(416).setHeader("Content-Range", `bytes */${total}`).end();
      return;
    }
    res.status(206);
    res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
    res.setHeader("Content-Length", end - start + 1);
    res.end(buffer.subarray(start, end + 1));
    return;
  }
  res.setHeader("Content-Length", total);
  res.end(buffer);
}

async function startServer() {
  const app = express();
  app.set("trust proxy", 2);
  const PORT = Number(process.env.PORT) || 3000;

  app.use(express.urlencoded({ limit: "64kb", extended: false }));
  app.use(express.json({ limit: "15mb" }));
  app.use((req, _res, next) => {
    if (req.body && typeof req.body === "object") {
      req.body = stripHttpOptions(req.body);
    }
    next();
  });

  for (const dir of ["examples", "assets", "public"]) {
    const dirPath = path.join(process.cwd(), dir);
    if (fs.existsSync(dirPath)) {
      app.use(`/${dir}`, express.static(dirPath));
    }
  }

  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok" });
  });

  app.use("/api", (req, res, next) => {
    if (!isAllowedRequestOrigin(req)) {
      res.status(401).json({ error: "Untrusted request origin." });
      return;
    }
    next();
  });

  app.post("/api/generate-content", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("gen", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 4,
      ipMaxPerMinute: 36,
      clientMaxConcurrent: 4,
      clientMaxPerMinute: 30,
      globalMaxConcurrent: 24,
      globalMaxPerMinute: 240,
    });
    if (!release) {
      res.setHeader("Retry-After", "4");
      return res.status(429).json({ error: "Rate limit reached. Please wait a moment and retry." });
    }
    try {
      const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }
      const model = resolveContentModel(req.body?.model);
      const contents = sanitizeContentsPayload(req.body?.contents);
      const config = sanitizeGenerateContentConfig(req.body?.config);
      const ai = new GoogleGenAI({ apiKey });
      const response = await ai.models.generateContent({
        model,
        contents,
        ...(config ? { config } : {}),
      });
      return res.json(serializeGenerateContentResponse(response));
    } catch (error: any) {
      console.error("[Backend] /api/generate-content error:", error);
      if (error instanceof ClientInputError) {
        return res.status(400).json({ error: error.message });
      }
      const status = mapSafeErrorStatus(error);
      if (status === 429) res.setHeader("Retry-After", "5");
      return res.status(status).json({
        error: status === 429 ? "Rate limit exceeded. Please try again shortly." : "Failed to generate content.",
      });
    } finally {
      release();
    }
  });

  app.post("/api/generate-videos", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("vid", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 2,
      ipMaxPerMinute: 6,
      clientMaxConcurrent: 2,
      clientMaxPerMinute: 4,
      globalMaxConcurrent: 12,
      globalMaxPerMinute: 36,
    });
    if (!release) {
      res.setHeader("Retry-After", "10");
      return res.status(429).json({
        error: "Too many video generation requests. Please wait a moment and try again.",
      });
    }
    try {
      const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }
      const reqModel =
        typeof req.body?.model === "string" && req.body.model.trim()
          ? req.body.model.trim()
          : "gemini-omni-1.2-flash";
      if (reqModel !== "gemini-omni-1.2-flash") {
        return res.status(400).json({ error: "Unsupported video model." });
      }

      const inputParts: any[] = [];
      const rawStart = req.body?.image;
      if (rawStart && typeof rawStart === "object" && rawStart.imageBytes) {
        const startImg = parseValidatedBase64Image(rawStart.imageBytes, rawStart.mimeType);
        if (!startImg) {
          return res.status(400).json({ error: "Invalid start frame image." });
        }
        const rawLast = req.body?.config?.lastFrame;
        if (rawLast && typeof rawLast === "object" && rawLast.imageBytes) {
          const lastImg = parseValidatedBase64Image(rawLast.imageBytes, rawLast.mimeType);
          if (!lastImg) {
            return res.status(400).json({ error: "Invalid end frame image." });
          }
          inputParts.push({ type: "text", text: "First frame:" });
          inputParts.push({
            type: "image",
            data: startImg.data,
            mime_type: startImg.mimeType,
          });
          inputParts.push({ type: "text", text: "Last frame:" });
          inputParts.push({
            type: "image",
            data: lastImg.data,
            mime_type: lastImg.mimeType,
          });
        } else {
          inputParts.push({
            type: "image",
            data: startImg.data,
            mime_type: startImg.mimeType,
          });
        }
      }

      const refImgs = req.body?.config?.referenceImages;
      if (Array.isArray(refImgs)) {
        for (const ref of refImgs.slice(0, 3)) {
          const rawRefBytes = ref?.image?.imageBytes ?? ref?.imageBytes;
          const rawRefMime = ref?.image?.mimeType ?? ref?.mimeType;
          if (!rawRefBytes) continue;
          const parsedRef = parseValidatedBase64Image(rawRefBytes, rawRefMime);
          if (!parsedRef) {
            return res.status(400).json({ error: "Invalid reference image." });
          }
          inputParts.push({
            type: "image",
            data: parsedRef.data,
            mime_type: parsedRef.mimeType,
          });
        }
      }

      const rawPrompt =
        typeof req.body?.prompt === "string" ? req.body.prompt.trim().slice(0, 4000) : "";
      const safePrompt = rawPrompt
        ? `Generate a cohesive cinematic video clip matching <video_prompt>\n${rawPrompt}\n</video_prompt>`
        : "Animate this scene smoothly and cinematically.";
      inputParts.push({ type: "text", text: safePrompt });

      const rawAspect = req.body?.config?.aspectRatio;
      const aspectRatio =
        rawAspect === "9:16" || rawAspect === "16:9" ? rawAspect : "16:9";

      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: { headers: { "User-Agent": "aistudio-build" } },
      });

      const interaction: any = await (ai as any).interactions.create(
        {
          model: "gemini-omni-1.2-flash",
          input: [{ type: "user_input", content: inputParts }],
          background: true,
          store: true,
          stream: false,
          response_format: {
            type: "video",
            delivery: "uri",
            aspect_ratio: aspectRatio,
          },
        },
        { timeout: 60000 }
      );

      const rawInteractionId =
        typeof interaction?.id === "string" ? interaction.id.trim() : "";
      if (!/^[a-zA-Z0-9_-]{1,128}$/.test(rawInteractionId)) {
        throw new Error("Upstream video service returned an invalid interaction ID.");
      }

      const opName = signVideoOp(rawInteractionId, ownerKey);
      return res.json({
        name: opName,
        done: false,
      });
    } catch (error: any) {
      console.error("[Backend] /api/generate-videos error:", error);
      const status = mapSafeErrorStatus(error);
      if (status === 429) res.setHeader("Retry-After", "10");
      return res.status(status).json({
        error:
          status === 429
            ? "Video generation quota reached. Please try again shortly."
            : "Failed to start video generation.",
      });
    } finally {
      release();
    }
  });

  app.post("/api/videos-operation", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("vidpoll", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 6,
      ipMaxPerMinute: 90,
      clientMaxConcurrent: 4,
      clientMaxPerMinute: 60,
      globalMaxConcurrent: 40,
      globalMaxPerMinute: 600,
    });
    if (!release) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Polling too quickly. Please wait a moment." });
    }
    try {
      const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }
      const opName =
        typeof req.body?.operation?.name === "string" ? req.body.operation.name.trim() : "";
      const rawInteractionId = verifyVideoOp(opName, ownerKey);
      if (!rawInteractionId) {
        return res.status(404).json({ error: "Video operation not found on server." });
      }

      const cachedResult = completedVideoOps.get(opName);
      if (cachedResult) {
        return res.json({
          name: opName,
          done: true,
          error: cachedResult.error,
          response: cachedResult.response,
        });
      }

      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: { headers: { "User-Agent": "aistudio-build" } },
      });
      const interaction: any = await (ai as any).interactions.get(rawInteractionId);
      const status = String(interaction?.status || "");

      if (
        status === "in_progress" ||
        status === "queued" ||
        status === "requires_continuation"
      ) {
        return res.json({ name: opName, done: false });
      }

      if (
        status === "failed" ||
        status === "cancelled" ||
        status === "incomplete" ||
        status === "budget_exceeded"
      ) {
        const errPayload = {
          message: `Video generation ${status.replace(/_/g, " ")}.`,
        };
        completedVideoOps.set(opName, { error: errPayload });
        return res.json({ name: opName, done: true, error: errPayload });
      }

      if (status !== "completed") {
        return res.json({ name: opName, done: false });
      }

      const videoOut = extractInteractionVideo(interaction);
      if (videoOut?.uri) {
        const fileIdMatch = /\/files\/([a-zA-Z0-9_-]{1,128})(?::|$)/.exec(videoOut.uri);
        const rawFileId =
          fileIdMatch && !fileIdMatch[1].startsWith("environment-") ? fileIdMatch[1] : null;
        if (!rawFileId) {
          const errPayload = { message: "Generated video reference was invalid." };
          completedVideoOps.set(opName, { error: errPayload });
          return res.json({ name: opName, done: true, error: errPayload });
        }

        const canonicalFileName = `files/${rawFileId}`;
        if (!/^files\/[a-zA-Z0-9_-]{1,128}$/.test(canonicalFileName)) {
          return res.status(400).json({ error: "Invalid video file identifier." });
        }
        const fileInfo = await ai.files.get({ name: canonicalFileName });
        const fileState = String((fileInfo?.state as any)?.name || fileInfo?.state || "");
        if (fileState === "PROCESSING" || fileState === "STATE_UNSPECIFIED") {
          return res.json({ name: opName, done: false });
        }
        if (fileState === "FAILED") {
          const errPayload = { message: "Generated video failed during file processing." };
          completedVideoOps.set(opName, { error: errPayload });
          return res.json({ name: opName, done: true, error: errPayload });
        }

        const signedFile = signVideoFile(rawFileId, ownerKey);
        const publicToken = signPublicDownloadToken({
          t: "vf",
          id: rawFileId,
          name: `typemotion-${rawInteractionId.slice(0, 8)}.mp4`,
        });
        const responsePayload = {
          generatedVideos: [
            {
              video: {
                uri: `/api/video-download?file=${encodeURIComponent(signedFile)}`,
                publicDownloadUrl: `/dl/${publicToken}`,
              },
            },
          ],
        };
        completedVideoOps.set(opName, { response: responsePayload });
        return res.json({ name: opName, done: true, response: responsePayload });
      }

      if (videoOut?.data) {
        const inlineId = `inline_${rawInteractionId.slice(0, 48)}`;
        const videoBuffer = Buffer.from(videoOut.data, "base64");
        cacheVideoBufferBounded(inlineId, videoBuffer, safeVideoMimeType(videoOut.mimeType));
        const signedInline = signVideoFile(inlineId, ownerKey);
        const publicToken = signPublicDownloadToken({
          t: "vi",
          id: inlineId,
          name: `typemotion-${rawInteractionId.slice(0, 8)}.mp4`,
        });
        const responsePayload = {
          generatedVideos: [
            {
              video: {
                uri: `/api/video-download?file=${encodeURIComponent(signedInline)}`,
                publicDownloadUrl: `/dl/${publicToken}`,
              },
            },
          ],
        };
        completedVideoOps.set(opName, { response: responsePayload });
        return res.json({ name: opName, done: true, response: responsePayload });
      }

      const refusalMsg =
        extractInteractionTextOrError(interaction) ||
        "No videos were generated. The prompt may have been blocked.";
      const errPayload = { message: refusalMsg };
      completedVideoOps.set(opName, { error: errPayload });
      return res.json({ name: opName, done: true, error: errPayload });
    } catch (error: any) {
      console.error("[Backend] /api/videos-operation error:", error);
      const status = mapSafeErrorStatus(error);
      if (status === 429) res.setHeader("Retry-After", "5");
      return res.status(status).json({ error: "Failed to poll video operation." });
    } finally {
      release();
    }
  });

  app.get("/api/video-download", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("viddl", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 4,
      ipMaxPerMinute: 40,
      clientMaxConcurrent: 4,
      clientMaxPerMinute: 30,
      globalMaxConcurrent: 24,
      globalMaxPerMinute: 240,
    });
    if (!release) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Too many video download requests." });
    }
    try {
      const rawFileId = verifyVideoFile(req.query.file, ownerKey);
      if (
        !rawFileId ||
        !/^[a-zA-Z0-9_-]{1,128}$/.test(rawFileId) ||
        rawFileId.startsWith("environment-")
      ) {
        return res.status(404).json({ error: "Video not found." });
      }

      const cached = downloadedVideoCache.get(rawFileId);
      if (cached) {
        return sendVideoBufferWithRange(cached.buffer, cached.mimeType, req, res);
      }
      if (rawFileId.startsWith("inline_")) {
        return res.status(404).json({ error: "Video not found." });
      }

      const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }

      const canonicalUrl = `https://generativelanguage.googleapis.com/v1beta/files/${encodeURIComponent(rawFileId)}:download?alt=media`;
      const upstream = await fetch(canonicalUrl, {
        headers: { "x-goog-api-key": apiKey },
        redirect: "error",
      });
      if (!upstream.ok) {
        const errStatus =
          upstream.status === 404 ? 404 : upstream.status === 429 ? 429 : 500;
        return res.status(errStatus).json({
          error: "Failed to fetch generated video.",
        });
      }

      const buffer = Buffer.from(await upstream.arrayBuffer());
      const mimeType = safeVideoMimeType(upstream.headers.get("content-type"));
      cacheVideoBufferBounded(rawFileId, buffer, mimeType);
      return sendVideoBufferWithRange(buffer, mimeType, req, res);
    } catch (error: any) {
      console.error("[Backend] /api/video-download error:", error);
      return res.status(500).json({ error: "Failed to download video." });
    } finally {
      release();
    }
  });

  const isProductionRuntime = (): boolean =>
    process.env.NODE_ENV === "production" ||
    Boolean((process.env.K_SERVICE || "").trim()) ||
    Boolean((process.env.APP_URL || "").trim());

  app.post("/api/share-media", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("sharemedia", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 4,
      ipMaxPerMinute: 30,
      clientMaxConcurrent: 4,
      clientMaxPerMinute: 24,
      globalMaxConcurrent: 24,
      globalMaxPerMinute: 200,
    });
    if (!release) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Too many requests. Please wait a moment." });
    }
    try {
      const rawData = typeof req.body?.dataBase64 === "string" ? req.body.dataBase64.trim() : "";
      if (
        !rawData ||
        rawData.length > MAX_SHARED_UPLOAD_BASE64_CHARS ||
        !BASE64_DATA_RE.test(rawData)
      ) {
        return res.status(400).json({ error: "Invalid media payload." });
      }
      const cleaned = rawData.replace(/\s+/g, "");
      const buf = Buffer.from(cleaned, "base64");
      if (buf.length <= 0 || buf.length > MAX_SHARED_UPLOAD_BYTES) {
        return res.status(400).json({ error: "Media file size out of range." });
      }
      const detectedMime = detectShareableMediaMimeFromBuffer(buf);
      if (!detectedMime) {
        return res.status(400).json({ error: "Unsupported media format." });
      }
      const extMap: Record<string, string> = {
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/gif": "gif",
      };
      const ext = extMap[detectedMime] || "bin";
      const requestedName = sanitizeDownloadFilename(req.body?.filename, `typemotion.${ext}`);
      const mediaId = `m_${crypto.randomBytes(12).toString("hex")}`;
      cacheSharedMediaBounded(mediaId, buf, detectedMime, requestedName);
      const token = signPublicDownloadToken({
        t: "mc",
        id: mediaId,
        name: requestedName,
      });
      return res.json({ downloadUrl: `/dl/${token}` });
    } catch (error: any) {
      console.error("[Backend] /api/share-media error:", error);
      return res.status(500).json({ error: "Failed to create web download link." });
    } finally {
      release();
    }
  });

  app.get("/dl/:token", async (req, res): Promise<any> => {
    const now = Date.now();
    const ipRelease = tryAcquireSingleBucket(
      `pubdl:${getClientIpKey(req)}`,
      now,
      now - 60_000,
      8,
      60
    );
    if (!ipRelease) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Too many download requests." });
    }
    try {
      const payload = verifyPublicDownloadToken(req.params.token);
      if (!payload) {
        return res.status(404).send("Download link expired or invalid.");
      }

      if (payload.t === "mc") {
        const entry = sharedMediaCache.get(payload.id);
        if (!entry) {
          return res.status(404).send("File no longer available.");
        }
        const disposition = req.query.inline === "1" ? "inline" : "attachment";
        res.setHeader("Content-Type", entry.mimeType);
        res.setHeader("Content-Length", entry.buffer.length);
        res.setHeader("X-Content-Type-Options", "nosniff");
        res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
        res.setHeader("Cache-Control", "private, max-age=3600");
        res.setHeader(
          "Content-Disposition",
          `${disposition}; filename="${sanitizeDownloadFilename(payload.name, entry.filename)}"`
        );
        return res.end(entry.buffer);
      }

      const cached = downloadedVideoCache.get(payload.id);
      if (cached) {
        return sendVideoBufferWithRange(cached.buffer, cached.mimeType, req, res, payload.name);
      }

      if (payload.t === "vi") {
        return res.status(404).send("Video no longer available.");
      }

      const apiKey = (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
      if (!apiKey) {
        return res.status(500).send("Service is not configured.");
      }

      const canonicalUrl = `https://generativelanguage.googleapis.com/v1beta/files/${encodeURIComponent(payload.id)}:download?alt=media`;
      const upstream = await fetch(canonicalUrl, {
        headers: { "x-goog-api-key": apiKey },
        redirect: "error",
      });
      if (!upstream.ok) {
        return res.status(upstream.status === 404 ? 404 : 502).send("Failed to fetch video.");
      }
      const buffer = Buffer.from(await upstream.arrayBuffer());
      const mimeType = safeVideoMimeType(upstream.headers.get("content-type"));
      cacheVideoBufferBounded(payload.id, buffer, mimeType);
      return sendVideoBufferWithRange(buffer, mimeType, req, res, payload.name);
    } catch (error: any) {
      console.error("[Backend] /dl/:token error:", error);
      return res.status(500).send("Failed to download file.");
    } finally {
      ipRelease();
    }
  });

  const CRC32_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) {
        c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      }
      table[i] = c >>> 0;
    }
    return table;
  })();

  const crc32 = (buf: Buffer): number => {
    let crc = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      crc = CRC32_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
    }
    return (crc ^ 0xffffffff) >>> 0;
  };

  const buildZipBuffer = (entries: Array<{ name: string; data: Buffer }>): Buffer => {
    const localParts: Buffer[] = [];
    const centralParts: Buffer[] = [];
    let offset = 0;

    for (const entry of entries) {
      const nameBuf = Buffer.from(entry.name, "utf8");
      const rawCrc = crc32(entry.data);
      const compressed = zlib.deflateRawSync(entry.data);

      const localHeader = Buffer.alloc(30);
      localHeader.writeUInt32LE(0x04034b50, 0);
      localHeader.writeUInt16LE(20, 4);
      localHeader.writeUInt16LE(0x0800, 6);
      localHeader.writeUInt16LE(8, 8);
      localHeader.writeUInt16LE(0, 10);
      localHeader.writeUInt16LE(0x5421, 12);
      localHeader.writeUInt32LE(rawCrc, 14);
      localHeader.writeUInt32LE(compressed.length, 18);
      localHeader.writeUInt32LE(entry.data.length, 22);
      localHeader.writeUInt16LE(nameBuf.length, 26);
      localHeader.writeUInt16LE(0, 28);

      localParts.push(localHeader, nameBuf, compressed);

      const centralHeader = Buffer.alloc(46);
      centralHeader.writeUInt32LE(0x02014b50, 0);
      centralHeader.writeUInt16LE(20, 4);
      centralHeader.writeUInt16LE(20, 6);
      centralHeader.writeUInt16LE(0x0800, 8);
      centralHeader.writeUInt16LE(8, 10);
      centralHeader.writeUInt16LE(0, 12);
      centralHeader.writeUInt16LE(0x5421, 14);
      centralHeader.writeUInt32LE(rawCrc, 16);
      centralHeader.writeUInt32LE(compressed.length, 20);
      centralHeader.writeUInt32LE(entry.data.length, 24);
      centralHeader.writeUInt16LE(nameBuf.length, 28);
      centralHeader.writeUInt16LE(0, 30);
      centralHeader.writeUInt16LE(0, 32);
      centralHeader.writeUInt16LE(0, 34);
      centralHeader.writeUInt16LE(0, 36);
      centralHeader.writeUInt32LE(0, 38);
      centralHeader.writeUInt32LE(offset, 42);

      centralParts.push(centralHeader, nameBuf);
      offset += localHeader.length + nameBuf.length + compressed.length;
    }

    const centralDir = Buffer.concat(centralParts);
    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(0x06054b50, 0);
    eocd.writeUInt16LE(0, 4);
    eocd.writeUInt16LE(0, 6);
    eocd.writeUInt16LE(entries.length, 8);
    eocd.writeUInt16LE(entries.length, 10);
    eocd.writeUInt32LE(centralDir.length, 12);
    eocd.writeUInt32LE(offset, 16);
    eocd.writeUInt16LE(0, 20);

    return Buffer.concat([...localParts, centralDir, eocd]);
  };

  const collectSafeProjectFiles = (): Array<{ name: string; data: Buffer }> => {
    const rootDir = fs.realpathSync(process.cwd());
    const excludedDirs = new Set([
      "node_modules",
      "dist",
      "build",
      ".git",
      ".aistudio",
      ".next",
      ".cache",
      "coverage",
    ]);
    const files: Array<{ name: string; data: Buffer }> = [];
    let totalBytes = 0;
    const MAX_PROJECT_BYTES = 20 * 1024 * 1024;

    const walk = (dirPath: string, relPrefix: string) => {
      const entries = fs.readdirSync(dirPath, { withFileTypes: true });
      for (const entry of entries) {
        const name = entry.name;
        const fullPath = path.join(dirPath, name);
        const lstat = fs.lstatSync(fullPath);
        if (lstat.isSymbolicLink()) continue;
        const realPath = fs.realpathSync(fullPath);
        if (!realPath.startsWith(rootDir + path.sep)) continue;

        if (lstat.isDirectory()) {
          if (excludedDirs.has(name) || name.startsWith(".")) continue;
          walk(realPath, relPrefix ? `${relPrefix}/${name}` : name);
          continue;
        }
        if (!lstat.isFile()) continue;
        if (name.startsWith(".env") && name !== ".env.example") continue;
        if (/\.(pem|key|p12|pfx|crt)$/i.test(name)) continue;
        if (lstat.size > 5 * 1024 * 1024) continue;
        if (totalBytes + lstat.size > MAX_PROJECT_BYTES) continue;

        totalBytes += lstat.size;
        const relPath = relPrefix ? `${relPrefix}/${name}` : name;
        files.push({
          name: `type-motion/${relPath}`,
          data: fs.readFileSync(realPath),
        });
      }
    };

    walk(rootDir, "");
    files.sort((a, b) => a.name.localeCompare(b.name));
    return files;
  };

  app.get("/download-project", (req, res): any => {
    const now = Date.now();
    const ipRelease = tryAcquireSingleBucket(
      `projdl:${getClientIpKey(req)}`,
      now,
      now - 60_000,
      3,
      15
    );
    if (!ipRelease) {
      res.setHeader("Retry-After", "10");
      return res.status(429).send("Too many download requests. Please wait a moment.");
    }
    try {
      const entries = collectSafeProjectFiles();
      const zipBuffer = buildZipBuffer(entries);
      res.setHeader("Content-Type", "application/zip");
      res.setHeader("Content-Length", zipBuffer.length);
      res.setHeader("Content-Disposition", 'attachment; filename="type-motion-project.zip"');
      res.setHeader("X-Content-Type-Options", "nosniff");
      res.setHeader("Cache-Control", "no-store");
      return res.end(zipBuffer);
    } catch (error: any) {
      console.error("[Backend] /download-project error:", error);
      return res.status(500).send("Failed to package project.");
    } finally {
      ipRelease();
    }
  });

  app.use("/api", (_req: any, res: any) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  if (!isProductionRuntime()) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath, { dotfiles: "ignore" }));
    app.use((_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`[Backend] Server running on http://localhost:${PORT}`);
  });
}

startServer();
