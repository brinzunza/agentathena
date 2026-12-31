import { fireEvent, render, screen } from '@testing-library/react';
import UploadQueue from './UploadQueue';

const row = (changes) => ({
  uploadId: 'p1', status: 'indexing', message: 'summarizing chunk 3/9', progress: 55, processing: true,
  fileName: 'a.pdf', totalFiles: 1, processedFiles: 1, stoppable: true, stopping: null, ...changes,
});
const show = (changes) => {
  const on = { onPause: jest.fn(), onResume: jest.fn(), onCancel: jest.fn() };
  render(<UploadQueue uploadQueue={[row(changes)]} {...on} />);
  return on;
};
const buttons = () => screen.queryAllByRole('button').map((button) => button.textContent);

test.each([
  ['sending', { status: 'uploading', processing: false, stoppable: undefined }, ['pause', 'cancel']],
  ['paused while sending', { status: 'paused', processing: false, stoppable: undefined }, ['resume', 'cancel']],
  ['interrupted', { status: 'interrupted', processing: false, stoppable: undefined }, ['resume', 'cancel']],
  ['processing', {}, ['pause', 'cancel']],
  ['about to pause', { stopping: 'pause' }, ['resume', 'cancel']],
  ['paused while processing', { status: 'paused' }, ['resume', 'cancel']],
  ['being cancelled', { stopping: 'cancel' }, []],
  ['being saved', { status: 'cleanup', stoppable: false }, []],
  ['done', { status: 'completed', stoppable: false }, []],
])('%s', (_, changes, expected) => {
  show(changes);
  expect(buttons()).toEqual(expected);
});

test('the buttons act on their upload and say which file they are for', () => {
  const on = show({});
  fireEvent.click(screen.getByRole('button', { name: 'pause a.pdf' }));
  fireEvent.click(screen.getByRole('button', { name: 'cancel a.pdf' }));
  expect(on.onPause).toHaveBeenCalledWith('p1');
  expect(on.onCancel).toHaveBeenCalledWith('p1');
});

test('a paused upload says which files it is, also when the page only heard of it from the server', () => {
  show({ status: 'paused', fileName: undefined, files: ['a.pdf', 'b.pdf'] });
  expect(screen.getByText('a.pdf, b.pdf')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'resume a.pdf, b.pdf' })).toBeTruthy();
});

test('a job that was asked to pause says that it will, not what it is doing', () => {
  show({ stopping: 'pause' });
  expect(screen.getByText(/pausing after this step/)).toBeTruthy();
  expect(screen.queryByText(/summarizing/)).toBeNull();
});
