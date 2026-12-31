import axios from 'axios';
import { API_BASE } from './api';

export { reasonOf } from './api';

// The agent runtime's endpoints (backend/runtime_routes.py), as functions that return the data
const get = (url, config) => axios.get(`${API_BASE}${url}`, config).then((r) => r.data);
const send = (method, url, body) => axios({ method, url: `${API_BASE}${url}`, data: body }).then((r) => r.data);

export const loadEvals = (chatId) => get(`/chats/${chatId}/evals`);
export const saveEvals = (chatId, cases) => send('put', `/chats/${chatId}/evals`, { cases });
export const importQuestions = (chatId) => send('post', `/chats/${chatId}/evals/from-history`, {});
export const loadPresets = (chatId) => get(`/chats/${chatId}/experiments/presets`);
export const planExperiment = (chatId, spec) => send('post', `/chats/${chatId}/experiments/plan`, spec);
export const startExperiment = (chatId, spec) => send('post', `/chats/${chatId}/experiments`, { spec, confirm: true });
export const listExperiments = (chatId) => get(`/chats/${chatId}/experiments`);
export const loadExperiment = (chatId, id) => get(`/chats/${chatId}/experiments/${id}`);
export const stopExperiment = (chatId, id) => send('post', `/chats/${chatId}/experiments/${id}/stop`);
export const applyExperiment = (chatId, id, variant) => send('post', `/chats/${chatId}/experiments/${id}/apply`, { variant: variant || null });
export const deleteExperiment = (chatId, id) => send('delete', `/chats/${chatId}/experiments/${id}`);
export const loadStats = (chatId) => get(`/chats/${chatId}/runtime/stats`);
export const loadPrices = () => get('/runtime/prices');
export const savePrices = (prices) => send('put', '/runtime/prices', { prices });
