"use client";

import { useMemo, useState } from "react";
import {
  DEFAULT_ROUTER_CONFIG,
  FallbackRouter,
  ProviderInvocationError,
} from "../lib/router";
import type { CircuitSnapshot, RouteResult } from "../lib/types";

export default function HomePage() {
  const [prompt, setPrompt] = useState(
    "Summarize our Q4 incident response SLA in 3 bullet points."
  );
  const [failingProviders, setFailingProviders] = useState<Record<string, boolean>>({
    "claude-primary": false,
    "gemini-secondary": false,
    "local-ollama-fallback": false,
  });
  const [result, setResult] = useState<RouteResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [snapshots, setSnapshots] = useState<CircuitSnapshot[]>(() =>
    DEFAULT_ROUTER_CONFIG.providers.map((p) => ({
      provider: p.name,
      state: "closed",
      consecutiveFailures: 0,
      totalTrips: 0,
    }))
  );

  const router = useMemo(
    () =>
      new FallbackRouter(DEFAULT_ROUTER_CONFIG, async (provider, input) => {
        if (failingProviders[provider.name]) {
          const code = provider.kind === "claude" ? 429 : 503;
          const label =
            code === 429 ? "Rate limit exceeded (429)" : "Upstream unavailable (503)";
          throw new ProviderInvocationError(label, code, true);
        }
        return {
          latencyMs: provider.kind === "local" ? 42 : 118,
          content: `[${provider.name} / ${provider.model}] Routed response for: "${input.slice(
            0,
            64
          )}"`,
        };
      }),
    [failingProviders]
  );

  async function handleSimulateRoute() {
    setErrorMessage(null);
    try {
      const res = await router.route(prompt);
      setResult(res);
    } catch (err) {
      setResult(null);
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setSnapshots(router.snapshots());
    }
  }

  function toggleFail(name: string) {
    setFailingProviders((prev) => ({ ...prev, [name]: !prev[name] }));
  }

  function handleResetBreakers() {
    router.resetAll();
    setSnapshots(router.snapshots());
    setErrorMessage(null);
  }

  return (
    <main>
      <header style={{ marginBottom: "1.75rem" }}>
        <p style={{ color: "var(--accent)", fontWeight: 600, margin: 0 }}>
          YAML-Configured Failover Gateway
        </p>
        <h1 style={{ margin: "0.35rem 0 0.5rem" }}>
          Multi-Model Fallback Router (Claude / Gemini / Local LLM)
        </h1>
        <p style={{ color: "var(--muted)", margin: 0 }}>
          Simulate vendor rate limits (HTTP 429) and outages to observe automatic
          failover and circuit breaking across priority tiers.
        </p>
      </header>

      <section className="grid" style={{ marginBottom: "1.5rem" }}>
        {DEFAULT_ROUTER_CONFIG.providers.map((provider) => {
          const snap = snapshots.find((s) => s.provider === provider.name);
          const isFailing = Boolean(failingProviders[provider.name]);
          const circuitClass =
            snap?.state === "open"
              ? "badge-err"
              : snap?.state === "half_open"
              ? "badge-warn"
              : "badge-ok";

          return (
            <div key={provider.name} className="card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginBottom: "0.5rem",
                }}
              >
                <strong>
                  #{provider.priority} {provider.name}
                </strong>
                <span className={`badge ${circuitClass}`}>
                  {snap?.state ?? "closed"}
                </span>
              </div>
              <div style={{ color: "var(--muted)", fontSize: "0.9rem" }}>
                <div>Kind: {provider.kind}</div>
                <div>Model: {provider.model}</div>
                <div>Trips: {snap?.totalTrips ?? 0}</div>
              </div>
              <div style={{ marginTop: "0.85rem" }}>
                <button
                  type="button"
                  onClick={() => toggleFail(provider.name)}
                  style={{
                    width: "100%",
                    borderColor: isFailing ? "var(--err)" : "var(--panel-border)",
                    color: isFailing ? "var(--err)" : "var(--text)",
                  }}
                >
                  {isFailing ? "Simulating Outage / 429" : "Healthy (Click to Fail)"}
                </button>
              </div>
            </div>
          );
        })}
      </section>

      <section className="card" style={{ marginBottom: "1.5rem" }}>
        <label
          htmlFor="prompt-input"
          style={{ display: "block", fontWeight: 600, marginBottom: "0.5rem" }}
        >
          Prompt Payload
        </label>
        <textarea
          id="prompt-input"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
        />
        <div style={{ display: "flex", gap: "0.75rem", marginTop: "0.85rem" }}>
          <button type="button" className="primary" onClick={handleSimulateRoute}>
            Dispatch via Fallback Router
          </button>
          <button type="button" onClick={handleResetBreakers}>
            Reset Circuit Breakers
          </button>
        </div>
      </section>

      {errorMessage && (
        <section className="card" style={{ borderColor: "var(--err)" }}>
          <strong style={{ color: "var(--err)" }}>All Providers Failed</strong>
          <p style={{ marginBottom: 0 }}>{errorMessage}</p>
        </section>
      )}

      {result && (
        <section className="card">
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "0.75rem",
            }}
          >
            <strong>
              Served by {result.usedProvider} ({result.usedModel})
            </strong>
            <span className={`badge ${result.fallbackUsed ? "badge-warn" : "badge-ok"}`}>
              {result.fallbackUsed ? "Fallback Activated" : "Primary Tier"}
            </span>
          </div>
          <p style={{ marginTop: 0 }}>{result.content}</p>
          <h3 style={{ fontSize: "0.95rem", marginBottom: "0.5rem" }}>
            Attempt Trace ({result.attempts.length})
          </h3>
          <ul style={{ margin: 0, paddingLeft: "1.2rem", color: "var(--muted)" }}>
            {result.attempts.map((a, idx) => (
              <li key={`${a.provider}-${idx}`}>
                {a.provider} #{a.attemptNumber}: <strong>{a.status}</strong>
                {a.error ? ` — ${a.error}` : ` (${a.latencyMs} ms)`}
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  );
}
