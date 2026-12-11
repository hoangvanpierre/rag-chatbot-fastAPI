// Local-only synthetic ES256/JWKS fixture generator.
//
// Uses Node's built-in crypto. Private keys stay in this process and are never
// written to disk or logged. Output contains only public JWKs and tokens.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const outJson = path.join(here, "generated.json");
const outPython = path.join(here, "..", "poc_jwks.py");

const ISSUER = "https://poc-project.supabase.co/auth/v1";
const AUDIENCE = "authenticated";
const NOW = Math.floor(Date.now() / 1000);
const SUBJECT = crypto.randomUUID();
const SESSION_ID = crypto.randomUUID();

function b64url(input) {
  return Buffer.from(input).toString("base64url");
}

function publicJwk(publicKey, kid) {
  const jwk = publicKey.export({ format: "jwk" });
  return { ...jwk, kid, alg: "ES256", use: "sig" };
}

function signToken(header, payload, privateKey, { der = false } = {}) {
  const encodedHeader = b64url(JSON.stringify(header));
  const encodedPayload = b64url(JSON.stringify(payload));
  const signingInput = `${encodedHeader}.${encodedPayload}`;
  const signature = crypto.sign("sha256", Buffer.from(signingInput), {
    key: privateKey,
    dsaEncoding: der ? "der" : "ieee-p1363",
  });
  return `${signingInput}.${b64url(signature)}`;
}

function makeKey(kid) {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ec", {
    namedCurve: "P-256",
  });
  return { kid, publicKey, privateKey };
}

const primary = makeKey("poc-key-1");
const rotated = makeKey("poc-key-2");
const attacker = makeKey("poc-key-attacker");

const jwksV1 = { keys: [publicJwk(primary.publicKey, primary.kid)] };
const jwksV2 = { keys: [publicJwk(rotated.publicKey, rotated.kid)] };

const baseClaims = {
  iss: ISSUER,
  aud: AUDIENCE,
  exp: NOW + 3600,
  iat: NOW,
  sub: SUBJECT,
  role: "authenticated",
  session_id: SESSION_ID,
  is_anonymous: false,
};

const header = (kid) => ({ alg: "ES256", typ: "JWT", kid });

function token(claims, key = primary, kid = primary.kid) {
  return signToken(header(kid), claims, key.privateKey);
}

const valid = token(baseClaims);

const validParts = valid.split(".");
const tamperedPayload = {
  ...baseClaims,
  sub: crypto.randomUUID(),
};
const tampered = [
  validParts[0],
  b64url(JSON.stringify(tamperedPayload)),
  validParts[2],
].join(".");

const invalidSignature = signToken(
  header(primary.kid),
  baseClaims,
  attacker.privateKey,
);

const derSignature = signToken(header(primary.kid), baseClaims, primary.privateKey, {
  der: true,
});

const hsHeader = b64url(JSON.stringify({ alg: "HS256", typ: "JWT", kid: primary.kid }));
const hsPayload = b64url(JSON.stringify(baseClaims));
const hsInput = `${hsHeader}.${hsPayload}`;
const hsSignature = crypto
  .createHmac("sha256", Buffer.from("poc-local-hs256-not-a-real-key"))
  .update(hsInput)
  .digest();

const noneHeader = b64url(JSON.stringify({ alg: "none", typ: "JWT", kid: primary.kid }));
const nonePayload = b64url(JSON.stringify(baseClaims));

const tokens = {
  valid,
  expired: token({ ...baseClaims, exp: NOW - 3600 }),
  future_nbf: token({ ...baseClaims, nbf: NOW + 3600 }),
  wrong_issuer: token({ ...baseClaims, iss: "https://evil.example/auth/v1" }),
  wrong_audience: token({ ...baseClaims, aud: "service_role" }),
  wrong_role_anon: token({ ...baseClaims, role: "anon" }),
  service_role: token({ ...baseClaims, role: "service_role" }),
  anonymous: token({ ...baseClaims, is_anonymous: true }),
  missing_sub: token({ ...baseClaims, sub: undefined }),
  invalid_subject: token({ ...baseClaims, sub: "not-a-uuid" }),
  alg_none: `${noneHeader}.${nonePayload}.`,
  alg_hs256: `${hsInput}.${b64url(hsSignature)}`,
  tampered,
  invalid_signature: invalidSignature,
  der_signature: derSignature,
  unknown_kid: token(baseClaims, attacker, "unknown-kid-999"),
  rotated: token(baseClaims, rotated, rotated.kid),
  missing_kid: signToken({ alg: "ES256", typ: "JWT" }, baseClaims, primary.privateKey),
  oversized: "A".repeat(9000),
  malformed_base64url: "!!!.e30.c2ln",
  malformed_json: `${b64url('{"alg":')}.e30.c2ln`,
};

const cases = {
  valid: "ok",
  expired: "expired",
  future_nbf: "not_yet_valid",
  wrong_issuer: "invalid_issuer",
  wrong_audience: "invalid_audience",
  wrong_role_anon: "invalid_role",
  service_role: "invalid_role",
  anonymous: "anonymous_not_allowed",
  missing_sub: "missing_subject",
  invalid_subject: "invalid_subject",
  alg_none: "invalid_alg",
  alg_hs256: "invalid_alg",
  tampered: "invalid_signature",
  invalid_signature: "invalid_signature",
  der_signature: "invalid_signature",
  unknown_kid: "unknown_kid",
  rotated: "ok",
  missing_kid: "missing_kid",
  oversized: "token_too_large",
  malformed_base64url: "malformed_base64url",
  malformed_json: "malformed_json",
};

const payload = {
  generated_at: new Date().toISOString(),
  issuer: ISSUER,
  audience: AUDIENCE,
  subject: SUBJECT,
  session_id: SESSION_ID,
  jwks: { v1: jwksV1, v2: jwksV2 },
  tokens,
  cases,
};

fs.writeFileSync(outJson, `${JSON.stringify(payload, null, 2)}\n`, "utf8");

const pyLines = [
  '"""Generated public POC JWKS fixtures. No private key material."""',
  "",
  `JWKS_V1_JSON = ${JSON.stringify(JSON.stringify(jwksV1))}`,
  `JWKS_V2_JSON = ${JSON.stringify(JSON.stringify(jwksV2))}`,
  "",
];
fs.writeFileSync(outPython, pyLines.join("\n"), "utf8");

console.log(`generated ${outJson} (${Object.keys(tokens).length} synthetic tokens)`);
