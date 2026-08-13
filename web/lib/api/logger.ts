/**
 * Structured logging: one JSON object per line, so a log drain can index it.
 *
 * Every line carries the request id, which is also returned to the client in
 * `x-request-id`. That is the whole point -- a user reports an error, quotes the
 * id, and it locates the exact request.
 */

type Level = "debug" | "info" | "warn" | "error";

export type LogFields = Record<string, unknown>;

function emit(level: Level, message: string, fields: LogFields = {}) {
  const line = JSON.stringify({
    level,
    message,
    time: new Date().toISOString(),
    ...fields,
  });

  if (level === "error") console.error(line);
  else if (level === "warn") console.warn(line);
  else console.log(line);
}

export const log = {
  debug: (message: string, fields?: LogFields) => emit("debug", message, fields),
  info: (message: string, fields?: LogFields) => emit("info", message, fields),
  warn: (message: string, fields?: LogFields) => emit("warn", message, fields),
  error: (message: string, fields?: LogFields) => emit("error", message, fields),
};

/** Binds a request id (and anything else) onto every line from this request. */
export function withContext(context: LogFields) {
  return {
    debug: (message: string, fields?: LogFields) =>
      emit("debug", message, { ...context, ...fields }),
    info: (message: string, fields?: LogFields) =>
      emit("info", message, { ...context, ...fields }),
    warn: (message: string, fields?: LogFields) =>
      emit("warn", message, { ...context, ...fields }),
    error: (message: string, fields?: LogFields) =>
      emit("error", message, { ...context, ...fields }),
  };
}

export type Logger = ReturnType<typeof withContext>;
