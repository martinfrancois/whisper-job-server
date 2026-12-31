const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '..', 'app.py'), 'utf8');
const script = [...source.matchAll(/<script>([\s\S]*?)<\/script>/g)]
  .map(match => match[1]).find(script => script.includes('function renderJobs('));
assert.ok(script, 'The application UI script must be tested');

function loadUI(protocol = 'http:') {
  const cards = [];
  const sockets = [];
  const parakeetOption = { disabled: false };
  const elements = {
    'job-list': { innerHTML: '', appendChild: card => cards.push(card) },
    totalTime: { textContent: '' },
    language: { value: 'en' },
    model: { value: 'parakeet', querySelector: () => parakeetOption },
  };
  const context = vm.createContext({
    document: {
      getElementById: id => elements[id],
      createElement: () => ({}),
      addEventListener: () => {},
    },
    location: { protocol, host: 'transcription.example:8443' },
    WebSocket: function (url) { sockets.push(url); },
  });
  vm.runInContext(script, context);
  return { context, cards, sockets, elements, parakeetOption };
}

for (const field of ['original_filename', 'mode', 'language', 'model', 'status', 'error']) {
  test(`renders ${field} as escaped text`, () => {
    const { context, cards } = loadUI();
    const payload = '<img src=x onerror="window.xss=1"> & \'quoted\'';
    const job = {
      original_filename: 'tone.wav', input_file: 'tone.wav', mode: 'one',
      language: 'en', status: 'failed', [field]: payload,
    };
    context.renderJobs({ synthetic: job });
    assert.equal(cards.length, 1);
    assert.ok(!cards[0].innerHTML.includes('<img'));
    assert.ok(cards[0].innerHTML.includes('&lt;img src=x onerror=&quot;window.xss=1&quot;&gt; &amp; &#39;quoted&#39;'));
  });
}

for (const [progress, eta, expected] of [
  [0, null, 'calculating...'],
  [0, undefined, 'calculating...'],
  [100, 0, 'finishing up...'],
  [90, 1, 'finishing up...'],
  [40, 75, '1m 15s'],
]) {
  test(`processing job at ${progress}% with ETA ${eta} shows ${expected}`, () => {
    const { context, cards } = loadUI();
    context.renderJobs({ synthetic: {
      original_filename: 'tone.wav', mode: 'one', language: 'en', model: 'parakeet',
      status: 'processing', progress, eta,
    } });
    assert.ok(cards[0].innerHTML.includes(`(ETA: ${expected})`));
  });
}

test('retains job labels and download controls', () => {
  const { context, cards } = loadUI();
  context.renderJobs({ synthetic: {
    original_filename: 'tone.wav', mode: 'one', language: 'en', model: 'parakeet', status: 'done',
  } });
  assert.ok(cards[0].innerHTML.includes('tone.wav'));
  assert.ok(cards[0].innerHTML.includes('Language: English'));
  assert.ok(cards[0].innerHTML.includes('Model: Parakeet Unified'));
  assert.ok(cards[0].innerHTML.includes('href="/download/synthetic/without"'));
  assert.ok(cards[0].innerHTML.includes('href="/download/synthetic/with"'));
  assert.ok(cards[0].innerHTML.includes('data-job-id="synthetic" onclick="removeJob(this.dataset.jobId)"'));
});

test('escapes and encodes malicious job ids and clamps progress values', () => {
  const { context, cards } = loadUI();
  const badId = 'bad\'"<img src=x onerror=1>#?';
  context.renderJobs({
    [badId]: {
      original_filename: 'tone.wav', mode: 'one', language: 'en', model: 'parakeet', status: 'done',
    },
    proc: {
      original_filename: 'tone.wav', mode: 'one', language: 'en', model: 'parakeet',
      status: 'processing', progress: '50%"><img src=x onerror=1>', eta: 5,
    },
  });
  assert.equal(cards.length, 2);
  assert.ok(!cards[0].innerHTML.includes('<img'));
  assert.ok(cards[0].innerHTML.includes(`/download/${encodeURIComponent(badId).replaceAll("'", '&#39;')}/without`));
  assert.ok(cards[0].innerHTML.includes('data-job-id="bad&#39;&quot;&lt;img src=x onerror=1&gt;#?"'));
  assert.ok(!cards[1].innerHTML.includes('<img'));
  assert.ok(cards[1].innerHTML.includes('style="width: 0%"'));
  assert.ok(cards[1].innerHTML.includes('>0%<'));
});

test('falls back to job id when original_filename and input_file are missing or empty', () => {
  const { context, cards } = loadUI();
  context.renderJobs({
    job1: { mode: 'one', language: 'en', model: 'whisper', status: 'failed' },
    job2: { original_filename: '', input_file: '', mode: 'one', language: 'en', model: 'whisper', status: 'failed' },
    job3: { input_file: 'C:\\uploads\\clip.wav', mode: 'one', language: 'en', model: 'whisper', status: 'done' },
    job4: { input_file: 'jobs/abc/audio.wav', mode: 'one', language: 'en', model: 'whisper', status: 'done' },
  });
  assert.equal(cards.length, 4);
  assert.ok(cards[0].innerHTML.includes('>job1</div>'));
  assert.ok(cards[1].innerHTML.includes('>job2</div>'));
  assert.ok(cards[2].innerHTML.includes('>clip.wav</div>'));
  assert.ok(cards[3].innerHTML.includes('>audio.wav</div>'));
});

test('submitForm stops before upload when form validation fails or no file is selected', () => {
  let xhrCreated = false;
  let validityCalls = 0;
  const uploadButton = { disabled: false };
  const elements = {
    uploadForm: { reportValidity: () => { validityCalls += 1; return false; } },
    file: { files: [] },
    uploadButton,
    uploadProgress: { classList: { remove: () => {} } },
    progressBar: { style: {} },
    progressText: { textContent: '' },
  };
  const context = vm.createContext({
    document: { getElementById: id => elements[id], createElement: () => ({}), addEventListener: () => {} },
    location: { protocol: 'http:', host: 'transcription.example:8443' },
    WebSocket: function () {},
    XMLHttpRequest: function () { xhrCreated = true; },
    FormData: function () {},
  });
  vm.runInContext(script, context);
  context.submitForm();
  assert.equal(validityCalls, 1);
  assert.equal(uploadButton.disabled, false);
  assert.equal(xhrCreated, false);

  elements.uploadForm.reportValidity = () => true;
  context.submitForm();
  assert.equal(uploadButton.disabled, false);
  assert.equal(xhrCreated, false);
});

test('a retry after a 401 that fails validation leaves the upload button usable', () => {
  const requests = [];
  let valid = true;
  const uploadButton = { disabled: false };
  const hidden = new Set(['hidden']);
  const elements = {
    uploadForm: { reportValidity: () => valid },
    file: { files: [{}] },
    uploadButton,
    uploadProgress: { classList: { add: name => hidden.add(name), remove: name => hidden.delete(name) } },
    progressBar: { style: {} },
    progressText: { textContent: '' },
  };
  const context = vm.createContext({
    document: { getElementById: id => elements[id], createElement: () => ({}), addEventListener: () => {} },
    sessionStorage: { getItem: () => null, setItem: () => {} },
    prompt: () => 'token',
    XMLHttpRequest: function () {
      this.upload = {};
      this.open = this.setRequestHeader = this.send = () => {};
      requests.push(this);
    },
    FormData: function () {},
  });
  vm.runInContext(script, context);
  context.submitForm();
  assert.equal(uploadButton.disabled, true);

  valid = false;
  requests[0].status = 401;
  requests[0].onload();
  assert.equal(requests.length, 1);
  assert.equal(uploadButton.disabled, false);
  assert.ok(hidden.has('hidden'));

  valid = true;
  context.submitForm();
  requests[1].status = 401;
  requests[1].onload();
  assert.equal(requests.length, 3);
  assert.equal(uploadButton.disabled, true);
});

test('switches to Whisper for German and back to Parakeet for English', () => {
  const { context, elements, parakeetOption } = loadUI();
  elements.language.value = 'de';
  context.syncModelWithLanguage();
  assert.equal(elements.model.value, 'whisper');
  assert.equal(parakeetOption.disabled, true);
  elements.language.value = 'en';
  context.syncModelWithLanguage();
  assert.equal(elements.model.value, 'parakeet');
  assert.equal(parakeetOption.disabled, false);
});

for (const [protocol, expected] of [['http:', 'ws:'], ['https:', 'wss:']]) {
  test(`uses ${expected} for a page served over ${protocol}`, () => {
    const { context, sockets } = loadUI(protocol);
    context.connectWebSocket();
    assert.deepEqual(sockets, [`${expected}//transcription.example:8443/ws`]);
  });
}

test('queue ETAs put pending jobs behind a newer processing job', () => {
  const { context } = loadUI();
  const jobs = [
    { status: 'pending', estimated_time: 60 },
    { status: 'processing', eta: 500 },
    { status: 'pending', estimated_time: 30 },
    { status: 'deleting', estimated_time: 999 },
    { status: 'done', estimated_time: 999 },
  ];
  assert.equal(context.computeQueueEtas(jobs), 590);
  assert.deepEqual(jobs.map(j => j.etaFromNow), [560, 500, 590, 0, 0]);
});

test('queue ETAs accumulate pending jobs with no processing job', () => {
  const { context } = loadUI();
  const jobs = [
    { status: 'pending', estimated_time: 60 },
    { status: 'failed', estimated_time: 999 },
    { status: 'pending', estimated_time: 30 },
    { status: 'cancelled', estimated_time: 999 },
  ];
  assert.equal(context.computeQueueEtas(jobs), 90);
  assert.deepEqual(jobs.map(j => j.etaFromNow), [60, 0, 90, 0]);
});

test('queue ETAs put a restarted job behind the jobs already waiting', () => {
  const { context } = loadUI();
  const jobs = [
    { status: 'pending', created_at: 100, queued_at: 400, estimated_time: 60 },
    { status: 'processing', created_at: 200, eta: 500 },
    { status: 'pending', created_at: 300, estimated_time: 30 },
  ];
  assert.equal(context.computeQueueEtas(jobs), 590);
  assert.deepEqual(jobs.map(j => j.etaFromNow), [590, 500, 530]);
});
