export type ProviderKind = "claude" | "gemini" | "local" | "openai_compatible";

export type CircuitState = "closed" | "open" | "half_open";

export interface ProviderConfig {
  name: string;
  kind: ProviderKind;
  priority: number;
  enabled: boolean;
  model: string;
  endpoint: string;
  timeoutSeconds: number;
}

export interface RetryPolicy {
  maxRetries: number;
  baseDelayMs: number;
  maxDelayMs: number;
  backoffMultiplier: number;
  retryOnStatus: number[];
}

export interface CircuitBreakerConfig {
  failureThreshold: number;
  cooldownSeconds: number;
}

export interface RouterConfig {
  name: string;
  providers: ProviderConfig[];
  retry: RetryPolicy;
  circuitBreaker: CircuitBreakerConfig;
}

export interface RouteAttempt {
  provider: string;
  kind: ProviderKind;
  model: string;
  attemptNumber: number;
  status: "success" | "failed" | "skipped_circuit_open";
  latencyMs: number;
  statusCode?: number;
  error?: string;
  rateLimited?: boolean;
}

export interface RouteResult {
  usedProvider: string;
  usedModel: string;
  fallbackUsed: boolean;
  content: string;
  attempts: RouteAttempt[];
  totalLatencyMs: number;
}

export interface CircuitSnapshot {
  provider: string;
  state: CircuitState;
  consecutiveFailures: number;
  totalTrips: number;
}
