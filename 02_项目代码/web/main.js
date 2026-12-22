import './style.css'

const element = (id) => document.getElementById(id)
const engine = element('engine-status')
const modelSelect = element('model-select')
const upload = element('upload')
const fileInput = element('file')
const sample = element('sample')
const datasetControls = element('dataset-controls')
const datasetSelect = element('dataset-select')
const datasetSize = element('dataset-size')
const sliceSelect = element('slice-select')
const inspection = element('inspection')
const source = element('source-image')
const sourceViews = element('source-views')
const imageTab = element('image-view')
const labelTab = element('label-view')
const filename = element('filename')
const result = element('result-image')
const placeholder = element('result-placeholder')
const feedback = element('feedback')
const fraction = element('fraction')
const latency = element('latency')
const maskTab = element('mask-view')
const overlayTab = element('overlay-view')
const errorTab = element('error-view')
const download = element('download')
const legend = element('legend')
const evalTitle = element('eval-title')
const evalContext = element('eval-context')
const evalGroup = element('eval-group')
const evalSplit = element('eval-split')
const evalTable = element('eval-table')
const evalResults = element('eval-results')
const frames = element('frames')
const sequence = element('sequence')
const previous = element('previous')
const next = element('next')
const evalSets = element('eval-sets')
const resultBase = element('result-base')
const blend = element('blend')
const split = element('split-position')
const histogram = element('histogram')
const workspace = element('workspace')
const instructions = element('instructions')
const focusButton = element('focus-view')

const modelNames = Object.fromEntries(Array.from(modelSelect.options, (option) => [option.value, option.textContent]))
const percent = new Intl.NumberFormat('zh-CN', { style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2 })

const sampleInput = { name: 'ISBI 2012 测试切片 01', url: '/preview/slice01.png' }
const maxUpload = 2 * 1024 * 1024
let activeInput = sampleInput
let images = { overlay: result.getAttribute('src'), mask: download.getAttribute('href') }
let objectUrl
let view = 'overlay'
let performance = []

function setEngine(ready) {
  engine.dataset.ready = String(ready)
  engine.textContent = ready ? '推理引擎在线' : '推理引擎离线'
}

function setFeedback(message, error = false) {
  feedback.textContent = message
  feedback.classList.toggle('error', error)
  feedback.classList.toggle('done', !error && Boolean(images))
}

function setBusy(busy) {
  upload.disabled = busy
  sample.disabled = busy
  modelSelect.disabled = busy
  datasetSelect.disabled = busy
  sliceSelect.disabled = busy
  element('run-text').textContent = busy ? '分割中…' : '运行分割'
  sequence.inert = busy
  inspection.setAttribute('aria-busy', String(busy))
}

function renderView() {
  const showOverlay = view === 'overlay'
  const showErrors = view === 'errors'
  const displayed = images?.[view]
  result.hidden = !displayed
  resultBase.hidden = !images || !showOverlay
  element('blend-label').hidden = !images || !showOverlay
  element('error-legend').hidden = !displayed || !showErrors
  result.style.opacity = showOverlay ? blend.value / 100 : 1
  placeholder.hidden = Boolean(displayed)
  download.hidden = !images
  legend.hidden = !images || showErrors
  maskTab.disabled = !images
  overlayTab.disabled = !images
  errorTab.hidden = !activeInput.mask
  errorTab.disabled = !images?.errors
  overlayTab.setAttribute('aria-pressed', String(showOverlay))
  maskTab.setAttribute('aria-pressed', String(view === 'mask'))
  errorTab.setAttribute('aria-pressed', String(showErrors))
  if (images) download.href = images.mask
  if (displayed) {
    result.src = displayed
    result.alt = showErrors ? '蓝色为漏检，橙色为误检，浅灰为正确检出的膜' :
      showOverlay ? '青色为预测膜区' : '二值 PNG 掩膜，白色像素代表膜区域'
    legend.textContent = showOverlay ? '预测膜区' : '白色为膜区'
  }
}

function showSource(showLabel) {
  sourceViews.hidden = !activeInput.mask
  imageTab.setAttribute('aria-pressed', String(!showLabel))
  labelTab.setAttribute('aria-pressed', String(showLabel))
  element('source-title').textContent = showLabel ? '人工标注' : '输入原图'
  source.src = showLabel ? activeInput.mask : activeInput.url ?? objectUrl
  source.alt = showLabel ? `${activeInput.name} 人工标注，白色表示膜区域` : activeInput.name
}

function replaceSource(input) {
  if (objectUrl) URL.revokeObjectURL(objectUrl)
  objectUrl = input.file ? URL.createObjectURL(input.file) : undefined
  if (input.file || activeInput.file || (view === 'errors' && !input.mask)) view = 'overlay'
  activeInput = input
  showSource(Boolean(input.mask) && labelTab.getAttribute('aria-pressed') === 'true')
  resultBase.src = input.url ?? objectUrl
  setZoom(1)
  filename.textContent = input.name
  filename.title = input.name
}

function pngUrl(encoded) {
  const bytes = Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0))
  return URL.createObjectURL(new Blob([bytes], { type: 'image/png' }))
}

// Use the original pixels independently of the view, zoom level and overlay strength.
async function analyzeSlice() {
  const prediction = images
  const mask = new Image()
  mask.src = prediction.mask
  try {
    await Promise.all([resultBase.decode(), mask.decode()])
  } catch {
    return
  }
  if (images !== prediction) return
  const scratch = document.createElement('canvas')
  scratch.width = scratch.height = 512
  const ctx = scratch.getContext('2d', { willReadFrequently: true })
  ctx.drawImage(resultBase, 0, 0, 512, 512)
  const pixels = ctx.getImageData(0, 0, 512, 512).data
  ctx.drawImage(mask, 0, 0)
  const labels = ctx.getImageData(0, 0, 512, 512).data
  const counts = new Uint32Array(256)
  const membrane = new Uint32Array(256)
  for (let i = 0; i < pixels.length; i += 4) {
    const gray = Math.round(0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2])
    counts[gray]++
    if (labels[i]) membrane[gray]++
  }
  const chart = histogram.getContext('2d')
  const scale = histogram.height / Math.max(...counts)
  chart.clearRect(0, 0, histogram.width, histogram.height)
  for (const bins of [counts, membrane]) {
    chart.fillStyle = bins === counts ? '#72808e' : '#64e1c6'
    bins.forEach((height, i) => chart.fillRect(i * 2, histogram.height, 2, -Math.round(height * scale)))
  }
  if (!activeInput.mask) return

  const reference = new Image()
  reference.src = activeInput.mask
  try {
    await reference.decode()
  } catch {
    if (images === prediction) {
      if (view === 'errors') view = 'mask'
      renderView()
      setFeedback('标注未能加载，仍可查看和下载预测掩膜。', true)
    }
    return
  }
  if (images !== prediction) return
  ctx.drawImage(reference, 0, 0)
  const map = ctx.getImageData(0, 0, 512, 512)
  const totals = [0, 0, 0, 0]
  // 0 background, 1 false positive, 2 false negative, 3 true positive.
  const colors = [0x101c24, 0xff8122, 0x21bafa, 0xbbc6cc]
  for (let i = 0; i < labels.length; i += 4) {
    const key = (map.data[i] >= 128 ? 2 : 0) + (labels[i] ? 1 : 0)
    totals[key]++
    map.data[i] = colors[key] >> 16
    map.data[i + 1] = (colors[key] >> 8) & 255
    map.data[i + 2] = colors[key] & 255
  }
  const [, extra, missed, matched] = totals
  element('extra').textContent = extra.toLocaleString('zh-CN')
  element('missed').textContent = missed.toLocaleString('zh-CN')
  element('slice-dice').textContent = percent.format(2 * matched / (2 * matched + extra + missed))
  ctx.putImageData(map, 0, 0)
  prediction.errors = scratch.toDataURL()
  errorTab.hidden = false
  errorTab.disabled = false
  if (view === 'errors') renderView()
}

async function readSample(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error('切片加载失败，请重试。')
  return response.blob()
}

function highlightModel() {
  for (const row of evalResults.querySelectorAll('tr[data-model]')) {
    row.classList.toggle('selected-model', row.dataset.model === modelSelect.value)
  }
}

function renderPerformance() {
  const result = performance[evalSplit.selectedIndex]
  evalResults.replaceChildren()
  evalTable.hidden = !result
  element('eval-device').hidden = !result
  if (!result) {
    evalContext.textContent = '这一数据集的实测结果尚未发布。'
    return
  }
  evalContext.textContent = `${result.name} 共 ${result.slices} 张切片。${result.note}`
  element('eval-device').textContent = result.models.bce
    ? 'BCE 是昇腾对照组，两个可选模型均采用 CPU 复测结果。'
    : '两个模型均采用 CPU 复测结果。'
  for (const [model, scores] of Object.entries(result.models)) {
    const row = document.createElement('tr')
    row.dataset.model = model
    const name = document.createElement('th')
    name.scope = 'row'
    name.textContent = modelNames[model] ?? 'BCE'
    row.append(name)
    for (const metric of ['dice', 'precision', 'recall']) {
      const value = document.createElement('td')
      value.textContent = scores[metric] === null ? '—' : percent.format(scores[metric])
      if (scores[metric] !== null) value.style.setProperty('--value', scores[metric] * 100 + '%')
      row.append(value)
    }
    evalResults.append(row)
  }
  highlightModel()
}

function displayScores(dataset) {
  evalTitle.textContent = `${dataset.name} 逐片平均指标`
  for (const button of evalSets.children) {
    button.setAttribute('aria-pressed', String(button.value === dataset.id))
  }
  performance = dataset.performance ?? []
  evalGroup.hidden = performance.length < 2
  evalSplit.replaceChildren(...performance.map((result) => new Option(result.name)))
  renderPerformance()
}

function highlightSlice() {
  const i = sliceSelect.selectedIndex
  if (i < 0) return
  frames.querySelector('[aria-current]')?.removeAttribute('aria-current')
  const frame = frames.children[i]
  frame.setAttribute('aria-current', 'true')
  element('slice-count').textContent = `${String(i + 1).padStart(2, '0')} / ${frames.children.length}`
  previous.disabled = i === 0
  next.disabled = i === frames.children.length - 1
  if (frame.offsetLeft < frames.scrollLeft || frame.offsetLeft + frame.offsetWidth > frames.scrollLeft + frames.clientWidth) {
    frames.scrollLeft = frame.offsetLeft - (frames.clientWidth - frame.offsetWidth) / 2
  }
}

function runSlice(index) {
  if (sample.disabled || !sliceSelect.options[index]) return
  sliceSelect.selectedIndex = index
  highlightSlice()
  sample.click()
}

async function loadDatasets() {
  const response = await fetch('/api/datasets')
  if (!response.ok) throw new Error('无法读取切片库。')
  const { datasets } = await response.json()
  if (!datasets.length) return
  sampleInput.mask = datasets.find((dataset) => dataset.id === 'isbi2012')?.volumes[0].slices[0].mask
  sourceViews.hidden = !activeInput.mask

  function fillSlices() {
    const dataset = datasets[datasetSelect.selectedIndex]
    const thumbnails = []
    const groups = dataset.volumes.map((volume, volumeIndex) => {
      const group = document.createElement('optgroup')
      group.label = `${volume.name} · ${volume.annotation}`
      for (const slice of volume.slices) {
        const heldOut = slice.image.includes('/held-out/')
        const title = heldOut ? '留出' : volume.name.replace('官方测试卷', '测试卷')
        const option = new Option(`${title} · ${slice.name}`, slice.image)
        option.dataset.inputName = `${dataset.name} ${heldOut ? '训练卷留出' : volume.name} ${slice.name}`
        if (slice.mask) option.dataset.mask = slice.mask
        group.append(option)
        const frame = document.createElement('button')
        frame.title = option.text
        frame.setAttribute('aria-label', option.text)
        const index = thumbnails.length
        frame.addEventListener('click', () => runSlice(index))
        if (volumeIndex && slice === volume.slices[0]) frame.classList.add('division')
        const preview = new Image()
        preview.alt = ''
        preview.loading = 'lazy'
        preview.src = slice.image
        const number = document.createElement('span')
        number.textContent = (heldOut ? '留出 ' : '') + slice.name.replace('切片 ', '')
        frame.append(preview, number)
        thumbnails.push(frame)
      }
      return group
    })
    sliceSelect.replaceChildren(...groups)
    frames.replaceChildren(...thumbnails)
    frames.scrollLeft = 0
    datasetSize.textContent = `${thumbnails.length} 张切片`
    highlightSlice()
    displayScores(dataset)
  }

  datasetSelect.replaceChildren(...datasets.map((dataset) => new Option(dataset.name, dataset.id)))
  for (const dataset of datasets) {
    const button = document.createElement('button')
    button.value = dataset.id
    button.textContent = dataset.name
    button.addEventListener('click', () => displayScores(dataset))
    evalSets.append(button)
  }
  datasetControls.hidden = false
  sequence.hidden = false
  fillSlices()
  datasetSelect.addEventListener('change', fillSlices)
  sliceSelect.addEventListener('change', highlightSlice)
  element('run-text').textContent = '运行分割'
}

function clearPrediction() {
  for (const url of Object.values(images ?? {})) {
    if (url.startsWith('blob:')) URL.revokeObjectURL(url)
  }
  images = null
  histogram.getContext('2d').clearRect(0, 0, histogram.width, histogram.height)
  fraction.textContent = '—'
  latency.textContent = '—'
}

async function segment(input) {
  const model = modelSelect.value
  const modelName = modelSelect.selectedOptions[0].textContent
  const newInput = input !== activeInput
  setBusy(true)
  if (!newInput) {
    clearPrediction()
    placeholder.textContent = '正在生成预测结果…'
    renderView()
  }
  setFeedback(`正在使用 ${modelName} 处理 ${input.name}…`)
  try {
    const file = input.file ?? await readSample(input.url)
    const response = await fetch(`/api/segment?model=${encodeURIComponent(model)}`, {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'application/octet-stream' },
      body: file,
    })
    if (!response.ok) {
      const failure = await response.json().catch(() => ({}))
      throw new Error(failure.detail || `推理请求失败（HTTP ${response.status}）。`)
    }
    const prediction = await response.json()
    if (prediction.model !== model) throw new Error('推理服务返回的模型与所选模型不一致。')
    if (newInput) {
      clearPrediction()
      replaceSource(input)
      placeholder.textContent = '正在核对人工标注…'
    }
    images = { mask: pngUrl(prediction.mask_png), overlay: pngUrl(prediction.overlay_png) }
    download.download = `${input.name.replace(/\.[^.]+$/, '')}-${model}-mask.png`
    setReading(fraction, (prediction.membrane_fraction * 100).toFixed(2), '%')
    setReading(latency, prediction.inference_ms.toFixed(1), ' ms')
    void analyzeSlice()
    setEngine(true)
    setFeedback(`${modelName} 分割完成`)
  } catch (error) {
    placeholder.textContent = '当前切片没有可显示的结果'
    const message = error instanceof TypeError ? '网络连接失败，请检查连接后重试。' : error.message
    setFeedback(images ? `${message}已保留上次分割结果。` : message, true)
  } finally {
    renderView()
    setBusy(false)
  }
}

function setReading(target, reading, unit) {
  const label = document.createElement('small')
  label.textContent = unit
  target.replaceChildren(reading, label)
}

function uploadImage(file) {
  if (!file) return
  if (file.size > maxUpload) {
    setFeedback('文件超过 2 MiB，请压缩后重试。', true)
    return
  }
  void segment({ file, name: file.name })
}

upload.addEventListener('click', () => fileInput.click())
fileInput.addEventListener('change', () => {
  uploadImage(fileInput.files[0])
  fileInput.value = ''
})
upload.addEventListener('dragover', (event) => {
  event.preventDefault()
  if (!upload.disabled) upload.classList.add('dragging')
})
upload.addEventListener('dragleave', () => upload.classList.remove('dragging'))
upload.addEventListener('drop', (event) => {
  event.preventDefault()
  upload.classList.remove('dragging')
  if (!upload.disabled) uploadImage(event.dataTransfer.files[0])
})
sample.addEventListener('click', () => {
  const selected = sliceSelect.selectedOptions[0]
  void segment(selected ? { name: selected.dataset.inputName, url: selected.value, mask: selected.dataset.mask } : sampleInput)
})
modelSelect.addEventListener('change', () => {
  highlightModel()
  void segment(activeInput)
})
evalSplit.addEventListener('change', renderPerformance)
imageTab.addEventListener('click', () => showSource(false))
labelTab.addEventListener('click', () => showSource(true))
overlayTab.addEventListener('click', () => {
  view = 'overlay'
  renderView()
})
maskTab.addEventListener('click', () => {
  view = 'mask'
  renderView()
})
errorTab.addEventListener('click', () => {
  view = 'errors'
  renderView()
})

previous.addEventListener('click', () => runSlice(sliceSelect.selectedIndex - 1))
next.addEventListener('click', () => runSlice(sliceSelect.selectedIndex + 1))

function showEvaluation(show) {
  workspace.hidden = show
  element('evaluation').hidden = !show
  element(show ? 'work-tab' : 'eval-tab').removeAttribute('aria-current')
  element(show ? 'eval-tab' : 'work-tab').setAttribute('aria-current', 'page')
}

element('work-tab').addEventListener('click', () => showEvaluation(false))
element('eval-tab').addEventListener('click', () => showEvaluation(true))
element('guide').addEventListener('click', () => instructions.showModal())

function setComparison(swipe) {
  inspection.classList.toggle('swipe', swipe)
  element('divider').hidden = !swipe
  element('pair-view').setAttribute('aria-pressed', String(!swipe))
  element('swipe-view').setAttribute('aria-pressed', String(swipe))
}

element('pair-view').addEventListener('click', () => setComparison(false))
element('swipe-view').addEventListener('click', () => setComparison(true))
setComparison(matchMedia('(max-width: 640px)').matches)
split.addEventListener('input', () => inspection.style.setProperty('--split', split.value + '%'))
blend.addEventListener('input', () => {
  blend.style.setProperty('--fill', blend.value + '%')
  element('blend-value').value = blend.value + '%'
  result.style.opacity = blend.value / 100
})

// Use fractions of the viewport so both panes stay registered when switching layouts.
let zoom = 1
let panX = 0
let panY = 0
const zoomIn = element('zoom-in')
const zoomOut = element('zoom-out')
const coordinates = element('coordinates')

function moveImage(x, y) {
  const limit = (zoom - 1) / 2
  panX = Math.max(-limit, Math.min(limit, x))
  panY = Math.max(-limit, Math.min(limit, y))
  inspection.style.setProperty('--pan-x', panX * 100 + '%')
  inspection.style.setProperty('--pan-y', panY * 100 + '%')
}

function setZoom(value, x = 0, y = 0) {
  const ratio = value / zoom
  zoom = value
  moveImage(x - (x - panX) * ratio, y - (y - panY) * ratio)
  inspection.classList.toggle('zoomed', zoom > 1)
  inspection.style.setProperty('--zoom', zoom)
  element('zoom-level').textContent = zoom * 100 + '%'
  zoomOut.disabled = zoom === 1
  zoomIn.disabled = zoom === 4
}

zoomIn.addEventListener('click', () => setZoom(zoom + 0.5))
zoomOut.addEventListener('click', () => setZoom(zoom - 0.5))
element('zoom-level').addEventListener('click', () => setZoom(1))
for (const pane of inspection.querySelectorAll('.viewport')) {
  let drag
  pane.addEventListener('dblclick', (event) => {
    const rect = pane.getBoundingClientRect()
    setZoom(zoom === 1 ? 2 : 1, (event.clientX - rect.left) / rect.width - 0.5, (event.clientY - rect.top) / rect.height - 0.5)
  })
  pane.addEventListener('pointerdown', (event) => {
    if (zoom === 1 || event.button !== 0) return
    pane.setPointerCapture(event.pointerId)
    drag = { x: event.clientX, y: event.clientY, panX, panY }
    inspection.classList.remove('tracking')
  })
  pane.addEventListener('lostpointercapture', () => { drag = null })
  pane.addEventListener('pointermove', (event) => {
    const rect = pane.getBoundingClientRect()
    if (drag) {
      moveImage(drag.panX + (event.clientX - drag.x) / rect.width, drag.panY + (event.clientY - drag.y) / rect.height)
      return
    }
    if (event.pointerType === 'touch' || inspection.classList.contains('swipe')) return
    const x = (event.clientX - rect.left) / rect.width
    const y = (event.clientY - rect.top) / rect.height
    const pixel = (position, pan) => Math.max(0, Math.min(511, Math.floor(((position - 0.5 - pan) / zoom + 0.5) * 512)))
    coordinates.textContent = `X ${pixel(x, panX)}  Y ${pixel(y, panY)}`
    inspection.style.setProperty('--cursor-x', x * 100 + '%')
    inspection.style.setProperty('--cursor-y', y * 100 + '%')
    inspection.classList.add('tracking')
  })
  pane.addEventListener('pointerleave', () => {
    inspection.classList.remove('tracking')
    coordinates.textContent = 'X —  Y —'
  })
}

function toggleFocus() {
  const focused = document.body.classList.toggle('focus')
  focusButton.setAttribute('aria-pressed', String(focused))
  focusButton.title = focused ? '退出专注模式 (Esc)' : '专注模式 (F)'
  document.querySelector('.controls').inert = focused
  document.querySelector('.site-header').inert = focused
  focusButton.focus({ preventScroll: true })
}

focusButton.addEventListener('click', toggleFocus)
document.addEventListener('keydown', (event) => {
  if (instructions.open || workspace.hidden || event.altKey || event.ctrlKey || event.metaKey || event.isComposing) return
  if (event.key === 'Escape' && document.body.classList.contains('focus')) return toggleFocus()
  if (event.target.matches('select, input, textarea') || event.repeat) return
  if (event.key.toLowerCase() === 'f') toggleFocus()
  if (event.key === '0') setZoom(1)
  if (event.key === 'Enter' && !event.target.closest('button, a')) sample.click()
  if (event.key === 'ArrowLeft') previous.click()
  if (event.key === 'ArrowRight') next.click()
})

fetch('/api/health')
  .then((response) => setEngine(response.ok))
  .catch(() => setEngine(false))
loadDatasets().catch((error) => {
  evalContext.textContent = '无法读取评估数据，请检查服务后刷新页面。'
  setFeedback(error.message, true)
}).finally(() => {
  if (activeInput === sampleInput && images) void analyzeSlice()
})
