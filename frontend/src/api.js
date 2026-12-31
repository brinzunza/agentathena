// Where the backend is, and how to read what it says when something fails.

// The built app is served by the backend itself; the development server runs on a port of its own
export const API_BASE = process.env.NODE_ENV === 'production' ? '' : 'http://localhost:8000';

// The server's reason for refusing, as text. `detail` can be a string, an object with a message (model
// errors, uploads) or a list of them (settings, and anything FastAPI rejects before it reaches our code).
export function detailText(detail) {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => {
      const message = d.message || d.msg || String(d);
      return d.field ? `${d.field}: ${message}` : message;
    }).join('; ');
  }
  return detail?.message || '';
}

const lostConnection = (error) => (
  (error instanceof TypeError && /fetch|network|load failed/i.test(error.message)) || error.message === 'Network Error'
);

// Turns whatever a failed request threw into a message the user can act on, plus the backend's error code
// when it sent one (the page uses it to offer a shortcut to the settings).
export function readApiError(error) {
  if (lostConnection(error)) {
    return { message: "couldn't reach the server. make sure the backend is running.", code: 'unreachable' };
  }
  const detail = error.response?.data?.detail;
  return { message: detailText(detail) || error.message, code: detail?.code ?? error.errorCode };
}

// The reason the server gave, or a fallback written for the spot it is shown in
export const reasonOf = (error, fallback) => detailText(error?.response?.data?.detail) || fallback;
