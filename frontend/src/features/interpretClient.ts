import type {
  IntermediateRecord,
  InterpretationResult,
  InterpretErrorKind,
} from '../types/interpret';

const DEFAULT_INTERPRET_ENDPOINT = '/api/v1/interpret';

const ERROR_MESSAGES: Record<InterpretErrorKind, string> = {
  unconfigured:
    'Interpretation Unavailable: LLM service is not configured on the backend. Set LLM_API_KEY or enable LLM_MOCK_MODE=true and retry.',
  rate_limit:
    'Too Many Requests: Rate limit reached. Wait a moment before requesting another interpretation.',
  validation:
    'Interpretation Failed: Invalid recognition token payload. Please review your tokens and retry.',
  upstream:
    'Interpretation Failed: Upstream LLM service returned an invalid or failed response. Please retry.',
  network:
    'Interpretation Failed: Could not reach the translation backend. Verify the FastAPI server is running and retry.',
};

export class InterpretClientError extends Error {
  readonly kind: InterpretErrorKind;
  readonly status?: number;

  constructor(kind: InterpretErrorKind, message?: string, status?: number) {
    super(message ?? ERROR_MESSAGES[kind]);
    this.name = 'InterpretClientError';
    this.kind = kind;
    this.status = status;
  }
}

export function resolveInterpretEndpoint(): string {
  const env = (
    import.meta as { env?: Record<string, string | undefined> }
  ).env;
  const configured = env?.VITE_API_BASE_URL?.trim();
  if (!configured) {
    return DEFAULT_INTERPRET_ENDPOINT;
  }
  const normalized = configured.replace(/\/+$/, '');
  if (normalized.endsWith('/api/v1/interpret')) {
    return normalized;
  }
  return `${normalized}/api/v1/interpret`;
}

function mapStatusToErrorKind(status: number): InterpretErrorKind {
  if (status === 503) return 'unconfigured';
  if (status === 429) return 'rate_limit';
  if (status === 422) return 'validation';
  if (status >= 500) return 'upstream';
  return 'network';
}

export async function interpretTokens(
  record: IntermediateRecord,
  signal?: AbortSignal
): Promise<InterpretationResult> {
  const endpoint = resolveInterpretEndpoint();
  let response: Response;
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(record),
      signal,
    });
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') {
      throw error;
    }
    throw new InterpretClientError('network');
  }

  if (!response.ok) {
    const kind = mapStatusToErrorKind(response.status);
    throw new InterpretClientError(kind, ERROR_MESSAGES[kind], response.status);
  }

  try {
    return (await response.json()) as InterpretationResult;
  } catch {
    throw new InterpretClientError('network', ERROR_MESSAGES.network, response.status);
  }
}
