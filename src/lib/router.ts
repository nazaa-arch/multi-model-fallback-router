import {
  CircuitBreakerConfig,
  CircuitSnapshot,
  CircuitState,
  ProviderConfig,
  RouteAttempt,
  RouteResult,
  RouterConfig,
} from "./types";

export const DEFAULT_ROUTER_CONFIG: RouterConfig = {
  name: "enterprise-multi-model-router",
  retry: {
    maxRetries: 1,
    baseDelayMs: 150,
    maxDelayMs: 1500,
    backoffMultiplier: 2.0,
    retryOnStatus: [429, 500, 502, 503, 504],
  },
  circuitBreaker: {
    failureThreshold: 2,
    cooldownSeconds: 30,
  },
  providers: [
    {
      name: "claude-primary",
      kind: "claude",
      priority: 1,
      enabled: true,
      model: "claude-sonnet-4-5",
      endpoint: "https://api.anthropic.com/v1/messages",
      timeoutSeconds: 15,
    },
    {
      name: "gemini-secondary",
      kind: "gemini",
      priority: 2,
      enabled: true,
      model: "gemini-2.5-flash",
      endpoint:
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
      timeoutSeconds: 15,
    },
    {
      name: "local-ollama-fallback",
      kind: "local",
      priority: 3,
      enabled: true,
      model: "llama3.2:latest",
      endpoint: "http://127.0.0.1:11434/v1/chat/completions",
      timeoutSeconds: 30,
    },
  ],
};

export class CircuitBreaker {
  private state: CircuitState = "closed";
  private consecutiveFailures = 0;
  private openedUntil = 0;
  private totalTrips = 0;

  constructor(
    public readonly providerName: string,
    private readonly config: CircuitBreakerConfig,
    private readonly nowMs: () => number = () => Date.now()
  ) {}

  allowRequest(): boolean {
    const now = this.nowMs();
    if (this.state === "open" && now >= this.openedUntil) {
      this.state = "half_open";
    }
    return this.state !== "open";
  }

  recordSuccess(): void {
    this.state = "closed";
    this.consecutiveFailures = 0;
    this.openedUntil = 0;
  }

  recordFailure(retryAfterSeconds?: number): void {
    const now = this.nowMs();
    if (this.state === "half_open") {
      this.trip(now, retryAfterSeconds);
      return;
    }
    this.consecutiveFailures += 1;
    if (
      this.consecutiveFailures >= this.config.failureThreshold ||
      (retryAfterSeconds !== undefined && retryAfterSeconds > 0)
    ) {
      this.trip(now, retryAfterSeconds);
    }
  }

  private trip(now: number, retryAfterSeconds?: number): void {
    const cooldownSec = Math.max(
      this.config.cooldownSeconds,
      retryAfterSeconds ?? 0
    );
    this.state = "open";
    this.openedUntil = now + cooldownSec * 1000;
    this.totalTrips += 1;
  }

  reset(): void {
    this.state = "closed";
    this.consecutiveFailures = 0;
    this.openedUntil = 0;
  }

  snapshot(): CircuitSnapshot {
    const now = this.nowMs();
    if (this.state === "open" && now >= this.openedUntil) {
      this.state = "half_open";
    }
    return {
      provider: this.providerName,
      state: this.state,
      consecutiveFailures: this.consecutiveFailures,
      totalTrips: this.totalTrips,
    };
  }
}

export interface ProviderInvoker {
  (provider: ProviderConfig, prompt: string): Promise<{
    content: string;
    latencyMs: number;
  }>;
}

export class ProviderInvocationError extends Error {
  constructor(
    message: string,
    public readonly statusCode: number,
    public readonly retryable: boolean = true,
    public readonly retryAfterSeconds?: number
  ) {
    super(message);
  }
}

export class FallbackRouter {
  private readonly breakers = new Map<string, CircuitBreaker>();
  private readonly orderedProviders: ProviderConfig[];

  constructor(
    public readonly config: RouterConfig,
    private readonly invoker: ProviderInvoker
  ) {
    this.orderedProviders = [...config.providers]
      .filter((p) => p.enabled)
      .sort((a, b) => a.priority - b.priority);

    for (const p of this.orderedProviders) {
      this.breakers.set(p.name, new CircuitBreaker(p.name, config.circuitBreaker));
    }
  }

  async route(prompt: string): Promise<RouteResult> {
    const attempts: RouteAttempt[] = [];
    const primaryName = this.orderedProviders[0]?.name;
    const startedAt = Date.now();

    for (const provider of this.orderedProviders) {
      const breaker = this.breakers.get(provider.name)!;
      if (!breaker.allowRequest()) {
        attempts.push({
          provider: provider.name,
          kind: provider.kind,
          model: provider.model,
          attemptNumber: 0,
          status: "skipped_circuit_open",
          latencyMs: 0,
          error: "Circuit breaker is OPEN",
        });
        continue;
      }

      const maxAttempts = 1 + this.config.retry.maxRetries;
      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
          const res = await this.invoker(provider, prompt);
          breaker.recordSuccess();
          attempts.push({
            provider: provider.name,
            kind: provider.kind,
            model: provider.model,
            attemptNumber: attempt,
            status: "success",
            latencyMs: res.latencyMs,
            statusCode: 200,
          });
          return {
            usedProvider: provider.name,
            usedModel: provider.model,
            fallbackUsed: provider.name !== primaryName,
            content: res.content,
            attempts,
            totalLatencyMs: Date.now() - startedAt,
          };
        } catch (err) {
          const isInvokeErr = err instanceof ProviderInvocationError;
          const statusCode = isInvokeErr ? err.statusCode : 500;
          const retryable = isInvokeErr ? err.retryable : true;
          const retryAfter = isInvokeErr ? err.retryAfterSeconds : undefined;
          const message = err instanceof Error ? err.message : String(err);

          attempts.push({
            provider: provider.name,
            kind: provider.kind,
            model: provider.model,
            attemptNumber: attempt,
            status: "failed",
            latencyMs: 12,
            statusCode,
            error: message,
            rateLimited: statusCode === 429,
          });

          if (retryable || statusCode === 429) {
            breaker.recordFailure(retryAfter);
          }

          const stateAfter = breaker.snapshot().state;
          if (!retryable || attempt >= maxAttempts || stateAfter === "open") {
            break;
          }
        }
      }
    }

    throw new Error(
      `All configured providers failed: ${attempts
        .map((a) => `${a.provider}#${a.attemptNumber}:${a.error ?? a.status}`)
        .join("; ")}`
    );
  }

  snapshots(): CircuitSnapshot[] {
    return this.orderedProviders.map((p) => this.breakers.get(p.name)!.snapshot());
  }

  resetAll(): void {
    for (const breaker of this.breakers.values()) {
      breaker.reset();
    }
  }
}
