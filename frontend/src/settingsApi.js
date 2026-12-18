import axios from 'axios';
import { API_BASE } from './App';

// The settings schema doesn't change while the app runs, so it is fetched once and shared by everything that needs it
let request = null;

export function loadSchema() {
  if (!request) {
    request = axios.get(`${API_BASE}/settings/schema`).then((r) => r.data).catch((error) => { request = null; throw error; });
  }
  return request;
}
