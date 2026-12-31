import React from 'react';
import { render, screen } from '@testing-library/react';
import axios from 'axios';
import IndexPanel from './IndexPanel';

jest.mock('axios', () => ({ __esModule: true, default: { get: jest.fn(), post: jest.fn() } }));

const doc = { name: 'a', chunk_size: 1200, chunk_overlap: 200, chunk_splitter: 'markdown', chunk_summary_line: true, recorded: true };
const report = (extra) => ({ data: { built: [doc], stale: [], chunks: 3, estimate: { chunks: 3, model_calls: 0 }, rebuilding: false, job: null, ...extra } });

test('a rebuild that was already going on is picked up, survives a dropped connection, and ends with the new index', async () => {
  let reports = 0;
  const answers = [
    () => Promise.reject(new Error('Network Error')),
    () => Promise.resolve({ data: { status: 'indexing', progress: 40, message: 'rebuilding the index', current_file: 'a' } }),
    () => Promise.resolve({ data: { status: 'completed', progress: 100, message: 'done' } }),
  ];
  axios.get.mockImplementation((url) => {
    if (url.includes('/upload/status/job1')) return answers.shift()();
    reports += 1;
    return Promise.resolve(reports === 1 ? report({ rebuilding: true, job: 'job1' }) : report({ chunks: 9 }));
  });
  render(<IndexPanel chatId="c" version={0} unsaved={false} />);
  expect(await screen.findByText('40%', {}, { timeout: 3000 })).toBeTruthy();
  expect(await screen.findByText('9 chunks in the index', {}, { timeout: 3000 })).toBeTruthy();
  expect(screen.queryByRole('status')).toBeNull();
});
