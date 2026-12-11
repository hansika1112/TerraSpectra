import { useEffect, useRef, useState } from 'react'
import {
  Upload,
  FileImage,
  X,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
  Database,
  Download,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'

const API_URL = 'http://127.0.0.1:8000/api/process'
const EXPORT_API_URL = 'http://127.0.0.1:8000/api/export/features'
const BAND_API_URL = 'http://127.0.0.1:8000/api/preview/band'
const COMPARE_API_URL = 'http://127.0.0.1:8000/api/compare/bands'
const SPECTRAL_API_URL = 'http://127.0.0.1:8000/api/spectral-signature'
const supportedFormats = ['.tif', '.tiff', '.h5', '.hdf5']
const MAX_FILE_SIZE = 100 * 1024 * 1024

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function calculateSignatureSimilarity(firstSpectrum, secondSpectrum) {
  const pairs = firstSpectrum
    .map((value, index) => [value, secondSpectrum[index]])
    .filter(([first, second]) =>
      Number.isFinite(first) && Number.isFinite(second)
    )

  if (pairs.length < 2) return null

  const firstValues = pairs.map(([first]) => first)
  const secondValues = pairs.map(([, second]) => second)

  const firstMean = firstValues.reduce((sum, value) => sum + value, 0) / pairs.length
  const secondMean = secondValues.reduce((sum, value) => sum + value, 0) / pairs.length

  let dotProduct = 0
  let firstMagnitude = 0
  let secondMagnitude = 0
  let covariance = 0
  let firstVariance = 0
  let secondVariance = 0
  let squaredError = 0

  pairs.forEach(([first, second]) => {
    dotProduct += first * second
    firstMagnitude += first * first
    secondMagnitude += second * second

    const firstDifference = first - firstMean
    const secondDifference = second - secondMean

    covariance += firstDifference * secondDifference
    firstVariance += firstDifference ** 2
    secondVariance += secondDifference ** 2
    squaredError += (first - second) ** 2
  })

  const magnitude = Math.sqrt(firstMagnitude * secondMagnitude)
  const varianceMagnitude = Math.sqrt(firstVariance * secondVariance)
  const cosineSimilarity = magnitude > 0
    ? dotProduct / magnitude
    : null
  const spectralAngleDegrees = cosineSimilarity === null
    ? null
    : Math.acos(Math.min(1, Math.max(-1, cosineSimilarity))) * (180 / Math.PI)

  return {
    sampleCount: pairs.length,
    cosineSimilarity,
    spectralAngleDegrees,
    pearsonCorrelation: varianceMagnitude > 0
      ? covariance / varianceMagnitude
      : null,
    rmse: Math.sqrt(squaredError / pairs.length),
  }
}


function classifySpectralSimilarity(angle) {
  if (!Number.isFinite(angle)) {
    return { label: 'N/A', level: 'unavailable' }
  }

  if (angle <= 10) {
    return { label: 'High Similarity', level: 'high' }
  }

  if (angle <= 30) {
    return { label: 'Moderate Similarity', level: 'moderate' }
  }

  return { label: 'Low Similarity', level: 'low' }
}

export default function DatasetUpload() {
  const inputRef = useRef(null)

  const [file, setFile] = useState(null)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [datasets, setDatasets] = useState([])
  const [datasetKey, setDatasetKey] = useState('')
  const [result, setResult] = useState(null)
  const [bandIndex, setBandIndex] = useState(0)
  const [bandPreview, setBandPreview] = useState(null)
  const [bandLoading, setBandLoading] = useState(false)
  const [bandError, setBandError] = useState('')
  const bandCanvasRef = useRef(null)
  const bandRequestRef = useRef(0)
  const [compareBandA, setCompareBandA] = useState(0)
  const [compareBandB, setCompareBandB] = useState(1)
  const [comparison, setComparison] = useState(null)
  const [comparisonLoading, setComparisonLoading] = useState(false)
  const [comparisonError, setComparisonError] = useState('')
  const [selectedPixel, setSelectedPixel] = useState(null)
  const [spectralSignature, setSpectralSignature] = useState(null)
  const [comparisonSignatures, setComparisonSignatures] = useState([])
  const [signatureLoading, setSignatureLoading] = useState(false)
  const [signatureError, setSignatureError] = useState('')
  const [hoveredBand, setHoveredBand] = useState(null)
  const compareCanvasARef = useRef(null)
  const compareCanvasBRef = useRef(null)
  const signatureRequestRef = useRef(0)

  useEffect(() => {
    if (!bandPreview?.preview_data?.length || !bandCanvasRef.current) {
      return
    }

    const pixels = bandPreview.preview_data
    const height = pixels.length
    const width = pixels[0].length
    const canvas = bandCanvasRef.current
    const context = canvas.getContext('2d')

    canvas.width = width
    canvas.height = height

    const imageData = context.createImageData(width, height)

    for (let row = 0; row < height; row += 1) {
      for (let column = 0; column < width; column += 1) {
        const offset = (row * width + column) * 4
        const value = pixels[row][column]

        imageData.data[offset] = value
        imageData.data[offset + 1] = value
        imageData.data[offset + 2] = value
        imageData.data[offset + 3] = 255
      }
    }

    context.putImageData(imageData, 0, 0)

    if (bandPreview.original_shape) {
      const originalHeight = bandPreview.original_shape[0]
      const originalWidth = bandPreview.original_shape[1]
      const rowStep = Math.ceil(originalHeight / height)
      const columnStep = Math.ceil(originalWidth / width)

      const pixelsToMark = comparisonSignatures.length
        ? comparisonSignatures
        : selectedPixel
          ? [{ row: selectedPixel.row, column: selectedPixel.column }]
          : []

      pixelsToMark.forEach((pixel, index) => {
        const markerX = Math.floor(pixel.column / columnStep)
        const markerY = Math.floor(pixel.row / rowStep)

        context.beginPath()
        context.arc(
          markerX + 0.5,
          markerY + 0.5,
          Math.max(3, Math.min(width, height) * 0.025),
          0,
          Math.PI * 2
        )
        context.strokeStyle = [
          '#ff4d8d',
          '#67e8f9',
          '#facc15',
          '#a78bfa',
          '#4ade80',
        ][index % 5]
        context.lineWidth = Math.max(1, Math.min(width, height) / 128)
        context.stroke()
      })
    }
  }, [bandPreview, selectedPixel, comparisonSignatures])

  useEffect(() => {
    if (!comparison) return

    const renderPreview = (preview, canvas) => {
      if (!preview?.preview_data?.length || !canvas) return

      const pixels = preview.preview_data
      const height = pixels.length
      const width = pixels[0].length
      const context = canvas.getContext('2d')

      canvas.width = width
      canvas.height = height

      const imageData = context.createImageData(width, height)

      for (let row = 0; row < height; row += 1) {
        for (let column = 0; column < width; column += 1) {
          const offset = (row * width + column) * 4
          const value = pixels[row][column]

          imageData.data[offset] = value
          imageData.data[offset + 1] = value
          imageData.data[offset + 2] = value
          imageData.data[offset + 3] = 255
        }
      }

      context.putImageData(imageData, 0, 0)
    }

    renderPreview(comparison.band_a, compareCanvasARef.current)
    renderPreview(comparison.band_b, compareCanvasBRef.current)
  }, [comparison])

  function handleFile(selectedFile) {
    if (!selectedFile) return

    const extension = selectedFile.name
      .slice(selectedFile.name.lastIndexOf('.'))
      .toLowerCase()

    if (!supportedFormats.includes(extension)) {
      setError('Unsupported format. Please select a TIFF or HDF5 file.')
      return
    }

    if (selectedFile.size > MAX_FILE_SIZE) {
      setError('File exceeds the 100 MB upload limit.')
      return
    }

    setFile(selectedFile)
    setError('')
    setDatasets([])
    setDatasetKey('')
    setResult(null)
    setBandPreview(null)
    setComparison(null)
    setComparisonError('')
    setCompareBandA(0)
    setCompareBandB(1)
    setBandIndex(0)
    setBandError('')
    setSelectedPixel(null)
    setSpectralSignature(null)
    setComparisonSignatures([])
    setSignatureError('')
    setSignatureLoading(false)
    signatureRequestRef.current += 1
    bandRequestRef.current += 1
  }

  function handleDrop(event) {
    event.preventDefault()
    setDragging(false)
    handleFile(event.dataTransfer.files[0])
  }

  function clearFile() {
    setFile(null)
    setError('')
    setDatasets([])
    setDatasetKey('')
    setResult(null)
    setBandPreview(null)
    setComparison(null)
    setComparisonError('')
    setCompareBandA(0)
    setCompareBandB(1)
    setBandIndex(0)
    setBandError('')
    setSelectedPixel(null)
    setSpectralSignature(null)
    setComparisonSignatures([])
    setSignatureError('')
    setSignatureLoading(false)
    signatureRequestRef.current += 1
    bandRequestRef.current += 1

    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  async function fetchBandPreview(index, selectedKey = datasetKey) {
    if (!file) return

    const requestId = ++bandRequestRef.current
    setBandLoading(true)
    setBandError('')

    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('band_index', String(index))

      if (selectedKey) {
        formData.append('dataset_key', selectedKey)
      }

      const response = await fetch(BAND_API_URL, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Band preview failed.')
      }

      if (requestId === bandRequestRef.current) {
        setBandPreview(data)
      }
    } catch (err) {
      if (requestId === bandRequestRef.current) {
        setBandError(
          err.message.includes('Failed to fetch')
            ? 'Cannot connect to TerraSpectra API.'
            : err.message
        )
        setBandPreview(null)
      }
    } finally {
      if (requestId === bandRequestRef.current) {
        setBandLoading(false)
      }
    }
  }

  async function handleBandCanvasClick(event) {
    if (!file || !bandPreview) return

    const rect = event.currentTarget.getBoundingClientRect()
    if (!rect.width || !rect.height) return

    const previewHeight = bandPreview.preview_shape[0]
    const previewWidth = bandPreview.preview_shape[1]
    const originalHeight = bandPreview.original_shape[0]
    const originalWidth = bandPreview.original_shape[1]

    const previewColumn = Math.min(
      previewWidth - 1,
      Math.max(0, Math.floor(
        ((event.clientX - rect.left) / rect.width) * previewWidth
      ))
    )

    const previewRow = Math.min(
      previewHeight - 1,
      Math.max(0, Math.floor(
        ((event.clientY - rect.top) / rect.height) * previewHeight
      ))
    )

    const columnStep = Math.ceil(originalWidth / previewWidth)
    const rowStep = Math.ceil(originalHeight / previewHeight)

    const column = Math.min(
      originalWidth - 1,
      previewColumn * columnStep
    )

    const row = Math.min(
      originalHeight - 1,
      previewRow * rowStep
    )

    const requestId = ++signatureRequestRef.current

    setSelectedPixel({ row, column })
    setSpectralSignature(null)
    setSignatureError('')
    setSignatureLoading(true)

    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('row', String(row))
      formData.append('column', String(column))

      if (datasetKey) {
        formData.append('dataset_key', datasetKey)
      }

      const response = await fetch(SPECTRAL_API_URL, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Spectral signature extraction failed.')
      }

      if (requestId === signatureRequestRef.current) {
        setSpectralSignature(data)
        setComparisonSignatures((previous) => {
          if (previous.some(
            (pixel) => pixel.row === row && pixel.column === column
          )) {
            return previous
          }

          if (previous.length >= 5) {
            return previous
          }

          return [...previous, data]
        })
      }
    } catch (err) {
      if (requestId === signatureRequestRef.current) {
        setSignatureError(
          err.message.includes('Failed to fetch')
            ? 'Cannot connect to TerraSpectra API.'
            : err.message
        )
      }
    } finally {
      if (requestId === signatureRequestRef.current) {
        setSignatureLoading(false)
      }
    }
  }

  async function fetchBandComparison() {
    if (!file || !bandPreview || comparisonLoading) return

    setComparisonLoading(true)
    setComparisonError('')
    setComparison(null)

    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('band_a', String(compareBandA))
      formData.append('band_b', String(compareBandB))

      if (datasetKey) {
        formData.append('dataset_key', datasetKey)
      }

      const response = await fetch(COMPARE_API_URL, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Band comparison failed.')
      }

      setComparison(data)
    } catch (err) {
      setComparisonError(
        err.message.includes('Failed to fetch')
          ? 'Cannot connect to TerraSpectra API.'
          : err.message
      )
    } finally {
      setComparisonLoading(false)
    }
  }

  async function processDataset(selectedKey = '') {
    if (!file || processing) return

    setProcessing(true)
    setError('')
    setResult(null)
    setBandPreview(null)
    setComparison(null)
    setComparisonError('')
    setCompareBandA(0)
    setCompareBandB(1)
    setBandError('')
    setSelectedPixel(null)
    setSpectralSignature(null)
    setComparisonSignatures([])
    setSignatureError('')
    setSignatureLoading(false)
    signatureRequestRef.current += 1

    try {
      const formData = new FormData()
      formData.append('file', file)

      if (selectedKey) {
        formData.append('dataset_key', selectedKey)
      }

      const response = await fetch(API_URL, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Dataset processing failed.')
      }

      if (data.status === 'dataset_selection_required') {
        setDatasets(data.datasets || [])
        setDatasetKey(data.datasets?.[0]?.name || '')
        return
      }

      if (data.status === 'success') {
        setResult(data)
        setDatasets([])
        setBandIndex(0)
        await fetchBandPreview(0, selectedKey || datasetKey)
      } else {
        throw new Error('Unexpected response from the processing server.')
      }
    } catch (err) {
      setError(
        err.message.includes('Failed to fetch')
          ? 'Cannot connect to TerraSpectra API. Make sure the backend server is running.'
          : err.message
      )
    } finally {
      setProcessing(false)
    }
  }


  function downloadBlob(blob, filename) {
    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }

  async function downloadFeatureCsv() {
    if (!file || !result || exporting) return

    setExporting(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', file)

      if (datasetKey) {
        formData.append('dataset_key', datasetKey)
      }

      const response = await fetch(EXPORT_API_URL, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const data = await response.json()
        throw new Error(data.detail || 'Feature CSV export failed.')
      }

      const blob = await response.blob()
      downloadBlob(blob, 'terraspectra_features.csv')
    } catch (err) {
      setError(
        err.message.includes('Failed to fetch')
          ? 'Cannot connect to TerraSpectra API. Make sure the backend server is running.'
          : err.message
      )
    } finally {
      setExporting(false)
    }
  }

  function downloadPcaReport() {
    if (!result) return

    const report = {
      project: 'TerraSpectra',
      report_type: 'PCA Analysis Report',
      generated_at: new Date().toISOString(),
      filename: result.filename,
      dataset_key: result.dataset_key,
      original_cube: result.original_cube,
      reduced_shape: result.reduced_shape,
      pca_components: result.pca_components,
      explained_variance: result.explained_variance,
      explained_variance_ratio: result.explained_variance_ratio,
      cumulative_variance_ratio: result.cumulative_variance_ratio,
      feature_names: result.feature_names,
      feature_count: result.feature_count,
      valid_pixel_count: result.valid_pixel_count,
      feature_summary: result.feature_summary,
      metadata: result.metadata || null,
    }

    const blob = new Blob(
      [JSON.stringify(report, null, 2)],
      { type: 'application/json' }
    )

    downloadBlob(blob, 'terraspectra_pca_report.json')
  }

  function downloadSignatureComparisonCsv() {
    if (!comparisonSignatures.length) return

    const bandCount = Math.max(
      ...comparisonSignatures.map((pixel) => pixel.spectrum.length)
    )

    const headers = [
      'Pixel',
      'Row',
      'Column',
      'Valid Bands',
      ...Array.from({ length: bandCount }, (_, index) => `Band ${index + 1}`),
    ]

    const escapeCsvValue = (value) => {
      const text = String(value ?? '')
      return /[",\n\r]/.test(text)
        ? `"${text.replace(/"/g, '""')}"`
        : text
    }

    const rows = comparisonSignatures.map((pixel, index) => [
      `Pixel ${index + 1}`,
      pixel.row,
      pixel.column,
      pixel.valid_bands,
      ...Array.from({ length: bandCount }, (_, bandIndex) => {
        const value = pixel.spectrum[bandIndex]
        return value !== null && Number.isFinite(value) ? value : ''
      }),
    ])

    const csv = [headers, ...rows]
      .map((row) => row.map(escapeCsvValue).join(','))
      .join('\r\n')

    const blob = new Blob(
      ['\uFEFF', csv],
      { type: 'text/csv;charset=utf-8;' }
    )

    downloadBlob(blob, 'terraspectra_spectral_comparison.csv')
  }

  function downloadSignatureSimilarityCsv() {
    if (!signatureSimilarityPairs.length) return

    const headers = [
      'Pixel 1 Row',
      'Pixel 1 Column',
      'Pixel 2 Row',
      'Pixel 2 Column',
      'Common Valid Bands',
      'Cosine Similarity (%)',
      'Spectral Angle (degrees)',
      'Pearson Correlation',
      'RMSE',
    ]

    const escapeCsvValue = (value) => {
      const text = String(value ?? '')
      return /[",\n\r]/.test(text)
        ? `"${text.replace(/"/g, '""')}"`
        : text
    }

    const rows = signatureSimilarityPairs.map((pair) => [
      pair.firstPixel.row,
      pair.firstPixel.column,
      pair.secondPixel.row,
      pair.secondPixel.column,
      pair.metrics?.sampleCount ?? '',
      pair.metrics?.cosineSimilarity !== null &&
      pair.metrics?.cosineSimilarity !== undefined
        ? (pair.metrics.cosineSimilarity * 100).toFixed(2)
        : '',
      pair.metrics?.spectralAngleDegrees !== null &&
      pair.metrics?.spectralAngleDegrees !== undefined
        ? pair.metrics.spectralAngleDegrees.toFixed(4)
        : '',
      pair.metrics?.pearsonCorrelation !== null &&
      pair.metrics?.pearsonCorrelation !== undefined
        ? pair.metrics.pearsonCorrelation.toFixed(4)
        : '',
      pair.metrics?.rmse !== undefined
        ? pair.metrics.rmse.toFixed(4)
        : '',
    ])

    const csv = [headers, ...rows]
      .map((row) => row.map(escapeCsvValue).join(','))
      .join('\r\n')

    const blob = new Blob(
      ['\uFEFF', csv],
      { type: 'text/csv;charset=utf-8;' }
    )

    downloadBlob(blob, 'terraspectra_similarity_report.csv')
  }

  function downloadSignatureComparisonPng() {
    const svgElement = document.querySelector('.signature-chart')

    if (!svgElement || !comparisonSignatures.length) return

    const svgClone = svgElement.cloneNode(true)

    svgClone.querySelectorAll('.signature-hover-overlay').forEach((element) => {
      element.remove()
    })

    svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
    svgClone.setAttribute('viewBox', '0 0 720 410')
    svgClone.setAttribute('width', '1440')
    svgClone.setAttribute('height', '820')

    svgClone.querySelectorAll('.signature-grid-line').forEach((line) => {
      line.setAttribute('stroke', '#dbe3ee')
      line.setAttribute('stroke-width', '1')
      line.setAttribute('stroke-dasharray', '4 5')
    })

    svgClone.querySelectorAll('.signature-axis').forEach((line) => {
      line.setAttribute('stroke', '#64748b')
      line.setAttribute('stroke-width', '1.5')
    })

    svgClone.querySelectorAll('.signature-axis-label').forEach((label) => {
      label.setAttribute('fill', '#475569')
      label.setAttribute('font-size', '11')
      label.setAttribute('font-family', 'Arial, sans-serif')
    })

    const background = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'rect'
    )
    background.setAttribute('width', '720')
    background.setAttribute('height', '410')
    background.setAttribute('fill', '#ffffff')
    svgClone.insertBefore(background, svgClone.firstChild)

    const namespace = 'http://www.w3.org/2000/svg'
    const legendTitle = document.createElementNS(namespace, 'text')
    legendTitle.setAttribute('x', '52')
    legendTitle.setAttribute('y', '285')
    legendTitle.setAttribute('fill', '#334155')
    legendTitle.setAttribute('font-size', '12')
    legendTitle.setAttribute('font-weight', 'bold')
    legendTitle.setAttribute('font-family', 'Arial, sans-serif')
    legendTitle.textContent = 'Selected Pixels'
    svgClone.appendChild(legendTitle)

    comparisonSignatures.forEach((pixel, index) => {
      const y = 307 + index * 20
      const color = signatureColors[index % signatureColors.length]

      const marker = document.createElementNS(namespace, 'line')
      marker.setAttribute('x1', '54')
      marker.setAttribute('x2', '76')
      marker.setAttribute('y1', String(y))
      marker.setAttribute('y2', String(y))
      marker.setAttribute('stroke', color)
      marker.setAttribute('stroke-width', '3')
      marker.setAttribute('stroke-linecap', 'round')
      svgClone.appendChild(marker)

      const label = document.createElementNS(namespace, 'text')
      label.setAttribute('x', '84')
      label.setAttribute('y', String(y + 4))
      label.setAttribute('fill', '#475569')
      label.setAttribute('font-size', '11')
      label.setAttribute('font-family', 'Arial, sans-serif')
      label.textContent = `Pixel ${index + 1} (Row ${pixel.row}, Column ${pixel.column})`
      svgClone.appendChild(label)
    })

    const svgBlob = new Blob(
      [new XMLSerializer().serializeToString(svgClone)],
      { type: 'image/svg+xml;charset=utf-8' }
    )

    const svgUrl = URL.createObjectURL(svgBlob)
    const image = new Image()

    image.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = 1440
      canvas.height = 820

      const context = canvas.getContext('2d')
      context.fillStyle = '#ffffff'
      context.fillRect(0, 0, canvas.width, canvas.height)
      context.drawImage(image, 0, 0, canvas.width, canvas.height)

      canvas.toBlob((blob) => {
        if (blob) {
          downloadBlob(blob, 'terraspectra_spectral_comparison.png')
        }
        URL.revokeObjectURL(svgUrl)
      }, 'image/png')
    }

    image.onerror = () => {
      URL.revokeObjectURL(svgUrl)
      setSignatureError('Unable to export the spectral comparison chart.')
    }

    image.src = svgUrl
  }

  const signatureColors = [
    '#ff4d8d',
    '#67e8f9',
    '#facc15',
    '#a78bfa',
    '#4ade80',
  ]

  const comparisonValues = comparisonSignatures.flatMap(
    (pixel) => pixel.spectrum.filter(
      (value) => value !== null && Number.isFinite(value)
    )
  )

  const signatureStatistics = comparisonSignatures.map((pixel, index) => {
    const values = pixel.spectrum.filter(
      (value) => value !== null && Number.isFinite(value)
    )

    if (!values.length) {
      return {
        pixel,
        index,
        count: 0,
        min: null,
        max: null,
        mean: null,
        standardDeviation: null,
      }
    }

    const min = Math.min(...values)
    const max = Math.max(...values)
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length

    const variance = values.reduce(
      (sum, value) => sum + (value - mean) ** 2,
      0
    ) / values.length

    return {
      pixel,
      index,
      count: values.length,
      min,
      max,
      mean,
      standardDeviation: Math.sqrt(variance),
    }
  })

  const signatureSimilarityPairs = comparisonSignatures.flatMap(
    (firstPixel, firstIndex) =>
      comparisonSignatures.slice(firstIndex + 1).map((secondPixel) => ({
        firstPixel,
        secondPixel,
        metrics: calculateSignatureSimilarity(
          firstPixel.spectrum,
          secondPixel.spectrum
        ),
      }))
  )

  const chartMin = comparisonValues.length
    ? Math.min(...comparisonValues)
    : 0

  const chartMax = comparisonValues.length
    ? Math.max(...comparisonValues)
    : 1

  const chartRange = chartMax - chartMin || 1

  const chartYAxisTicks = [35, 90, 145, 205].map((y) => ({
    y,
    value: chartMax - ((y - 35) / 170) * chartRange,
  }))

  const chartSegmentsByPixel = comparisonSignatures.map(
    (pixel, pixelIndex) => {
      const segments = []
      let currentSegment = []

      pixel.spectrum.forEach((value, index) => {
        if (value === null || !Number.isFinite(value)) {
          if (currentSegment.length) {
            segments.push(currentSegment)
            currentSegment = []
          }
          return
        }

        const x = 52 + (
          index / Math.max(pixel.spectrum.length - 1, 1)
        ) * 630

        const y = 205 - (
          (value - chartMin) / chartRange
        ) * 170

        currentSegment.push({ x, y, value, band: index + 1 })
      })

      if (currentSegment.length) {
        segments.push(currentSegment)
      }

      return {
        pixel,
        pixelIndex,
        color: signatureColors[pixelIndex % signatureColors.length],
        segments,
      }
    }
  )

  const validSpectrumValues = comparisonValues

  return (
    <section className="panel upload-panel">
      <div className="panel-header">
        <div>
          <h3>Hyperspectral Dataset Upload</h3>
          <p>Import satellite and remote sensing imagery</p>
        </div>
        <div className="upload-format-label">TIFF / HDF5</div>
      </div>

      <div
        className={`upload-dropzone ${dragging ? 'dragging' : ''}`}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".tif,.tiff,.h5,.hdf5"
          hidden
          onChange={(event) => handleFile(event.target.files[0])}
        />

        <div className="upload-icon">
          <Upload size={23} />
        </div>

        <h4>Drop your hyperspectral file here</h4>
        <p>or browse files from your computer</p>

        <button
          className="upload-browse-button"
          onClick={() => inputRef.current?.click()}
          type="button"
          disabled={processing}
        >
          <Upload size={15} /> Browse Files
        </button>

        <span className="upload-hint">
          Supported formats: .TIF, .TIFF, .H5, .HDF5 · Maximum 100 MB
        </span>
      </div>

      {error && (
        <div className="upload-error">
          <AlertCircle size={17} />
          <span>{error}</span>
        </div>
      )}

      {file && (
        <div className="selected-file">
          <div className="selected-file-icon">
            <FileImage size={20} />
          </div>

          <div className="selected-file-info">
            <strong>{file.name}</strong>
            <span>
              {formatSize(file.size)} · {file.name.split('.').pop().toUpperCase()}
            </span>
          </div>

          <div className="selected-file-status">
            <CheckCircle2 size={17} />
            <span>Validated</span>
          </div>

          <button
            className="remove-file-button"
            onClick={clearFile}
            type="button"
            aria-label="Remove selected file"
            disabled={processing}
          >
            <X size={17} />
          </button>
        </div>
      )}

      {file && (
        <button
          className="upload-browse-button"
          type="button"
          onClick={() => processDataset()}
          disabled={processing}
        >
          {processing ? (
            <>
              <LoaderCircle size={16} className="upload-spinner" />
              Uploading and Processing...
            </>
          ) : (
            <>
              <Database size={16} />
              Process Dataset
            </>
          )}
        </button>
      )}

      {datasets.length > 0 && (
        <div className="dataset-selection">
          <h4>Choose HDF5 Dataset</h4>
          <p>Multiple datasets were found. Select the hyperspectral cube to process.</p>

          <select
            value={datasetKey}
            onChange={(event) => setDatasetKey(event.target.value)}
            disabled={processing}
          >
            {datasets.map((dataset) => (
              <option key={dataset.name} value={dataset.name}>
                {dataset.name} — {dataset.shape.join(' × ')} ({dataset.dtype})
              </option>
            ))}
          </select>

          <button
            className="upload-browse-button"
            type="button"
            onClick={() => processDataset(datasetKey)}
            disabled={processing || !datasetKey}
          >
            {processing ? 'Processing...' : 'Process Selected Dataset'}
          </button>
        </div>
      )}

      {result && (
        <div className="processing-results">
          <div className="processing-success">
            <CheckCircle2 size={19} />
            <strong>Dataset processed successfully</strong>
          </div>

          <h4>Processing Summary</h4>

          <div className="processing-result-grid">
            <div>
              <span>Original Cube</span>
              <strong>{result.original_cube.shape.join(' × ')}</strong>
            </div>

            <div>
              <span>Reduced Cube</span>
              <strong>{result.reduced_shape.join(' × ')}</strong>
            </div>

            <div>
              <span>PCA Components</span>
              <strong>{result.pca_components}</strong>
            </div>

            <div>
              <span>Explained Variance</span>
              <strong>
                {(result.explained_variance * 100).toFixed(2)}%
              </strong>
            </div>

            <div>
              <span>Valid Pixels</span>
              <strong>{result.valid_pixel_count}</strong>
            </div>

            <div>
              <span>Spectral Features</span>
              <strong>{result.feature_count}</strong>
            </div>
          </div>

          {bandPreview && (
            <div className="band-explorer">
              <div className="band-explorer-header">
                <div>
                  <h4>Interactive Spectral Band Explorer</h4>
                  <p>Explore individual wavelengths across your hyperspectral cube</p>
                </div>
                <span>
                  Band {bandPreview.band_index + 1} / {bandPreview.band_count}
                </span>
              </div>

              <div className="band-preview-layout">
                <div className="band-image-frame">
                  <canvas
                    ref={bandCanvasRef}
                    onClick={handleBandCanvasClick}
                    aria-label={`Grayscale preview of spectral band ${bandIndex + 1}`}
                  />
                </div>

                <div className="band-stat-grid">
                  <div>
                    <span>Minimum</span>
                    <strong>{bandPreview.statistics.min?.toFixed(4) ?? 'N/A'}</strong>
                  </div>
                  <div>
                    <span>Maximum</span>
                    <strong>{bandPreview.statistics.max?.toFixed(4) ?? 'N/A'}</strong>
                  </div>
                  <div>
                    <span>Mean</span>
                    <strong>{bandPreview.statistics.mean?.toFixed(4) ?? 'N/A'}</strong>
                  </div>
                  <div>
                    <span>Std. Deviation</span>
                    <strong>{bandPreview.statistics.std?.toFixed(4) ?? 'N/A'}</strong>
                  </div>
                  <div>
                    <span>Valid Pixels</span>
                    <strong>{bandPreview.statistics.valid_pixels}</strong>
                  </div>
                  <div>
                    <span>Missing Pixels</span>
                    <strong>{bandPreview.statistics.missing_pixels}</strong>
                  </div>
                </div>
              </div>

              <div className="band-controls">
                <button
                  type="button"
                  aria-label="Previous spectral band"
                  onClick={() => {
                    const next = Math.max(0, bandIndex - 1)
                    setBandIndex(next)
                    fetchBandPreview(next)
                  }}
                  disabled={bandLoading || bandIndex === 0}
                >
                  <ChevronLeft size={17} />
                </button>

                <div className="band-slider-container">
                  <input
                    type="range"
                    min="0"
                    max={bandPreview.band_count - 1}
                    value={bandIndex}
                    onChange={(event) => {
                      const next = Number(event.target.value)
                      setBandIndex(next)
                      fetchBandPreview(next)
                    }}
                    aria-label="Select spectral band"
                    disabled={bandLoading}
                  />
                  <div className="band-slider-labels">
                    <span>Band 1</span>
                    <span>Band {bandPreview.band_count}</span>
                  </div>
                </div>

                <button
                  type="button"
                  aria-label="Next spectral band"
                  onClick={() => {
                    const next = Math.min(
                      bandPreview.band_count - 1,
                      bandIndex + 1
                    )
                    setBandIndex(next)
                    fetchBandPreview(next)
                  }}
                  disabled={bandLoading || bandIndex === bandPreview.band_count - 1}
                >
                  <ChevronRight size={17} />
                </button>
              </div>

              {bandLoading && (
                <p className="band-loading">
                  <LoaderCircle size={15} className="upload-spinner" />
                  Loading spectral band...
                </p>
              )}

              {bandError && (
                <p className="band-error">
                  <AlertCircle size={15} />
                  {bandError}
                </p>
              )}

              <p className="band-preview-caption">
                Preview: {bandPreview.preview_shape.join(' × ')} pixels
                {' · '}
                Original: {bandPreview.original_shape.join(' × ')} pixels
              </p>

              <div className="spectral-signature">
                <div className="spectral-signature-header">
                  <div>
                    <h4>Pixel Spectral Signature</h4>
                    <p>Click anywhere on the band preview to inspect its spectrum</p>
                  </div>
                  {selectedPixel && (
                    <span>
                      Row {selectedPixel.row}, Column {selectedPixel.column}
                    </span>
                  )}
                </div>

                {signatureLoading && (
                  <p className="band-loading">
                    <LoaderCircle size={15} className="upload-spinner" />
                    Extracting pixel spectrum...
                  </p>
                )}

                {signatureError && (
                  <p className="band-error">
                    <AlertCircle size={15} />
                    {signatureError}
                  </p>
                )}

                {comparisonSignatures.length > 0 && (
                  <div className="signature-selection-list">
                    <div className="signature-selection-header">
                      <span>Selected Pixels ({comparisonSignatures.length}/5)</span>
                      <button
                        type="button"
                        onClick={downloadSignatureComparisonCsv}
                      >
                        <Download size={14} />
                        Export CSV
                      </button>
                      <button
                        type="button"
                        onClick={downloadSignatureComparisonPng}
                      >
                        <Download size={14} />
                        Download PNG
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setComparisonSignatures([])
                          setSpectralSignature(null)
                          setSelectedPixel(null)
                          setSignatureError('')
                          signatureRequestRef.current += 1
                        }}
                      >
                        Clear all
                      </button>
                    </div>

                    {comparisonSignatures.map((pixel, index) => (
                      <div
                        className="signature-pixel-item"
                        key={`${pixel.row}-${pixel.column}`}
                      >
                        <span
                          className="signature-pixel-color"
                          style={{
                            backgroundColor: signatureColors[index % signatureColors.length],
                          }}
                        />
                        <span>
                          Pixel {index + 1} · Row {pixel.row}, Column {pixel.column}
                        </span>
                        <button
                          type="button"
                          aria-label={`Remove pixel at row ${pixel.row}, column ${pixel.column}`}
                          onClick={() => {
                            setComparisonSignatures((previous) =>
                              previous.filter(
                                (item) => item.row !== pixel.row || item.column !== pixel.column
                              )
                            )
                            if (
                              selectedPixel?.row === pixel.row &&
                              selectedPixel?.column === pixel.column
                            ) {
                              setSelectedPixel(null)
                              setSpectralSignature(null)
                            }
                          }}
                        >
                          <X size={14} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {spectralSignature && (
                  <div className="signature-stat-grid">
                    <div>
                      <span>Minimum</span>
                      <strong>{spectralSignature.statistics.min?.toFixed(4) ?? '—'}</strong>
                    </div>
                    <div>
                      <span>Maximum</span>
                      <strong>{spectralSignature.statistics.max?.toFixed(4) ?? '—'}</strong>
                    </div>
                    <div>
                      <span>Mean</span>
                      <strong>{spectralSignature.statistics.mean?.toFixed(4) ?? '—'}</strong>
                    </div>
                    <div>
                      <span>Standard Deviation</span>
                      <strong>{spectralSignature.statistics.std?.toFixed(4) ?? '—'}</strong>
                    </div>
                  </div>
                )}

                <div className="signature-chart-container">
                  {validSpectrumValues.length > 0 ? (
                    <svg
                      className="signature-chart"
                      viewBox="0 0 720 270"
                      role="img"
                      aria-label="Comparison of selected pixel spectral signatures"
                      onMouseMove={(event) => {
                        const bounds = event.currentTarget.getBoundingClientRect()
                        const pointerX = (
                          (event.clientX - bounds.left) / bounds.width
                        ) * 720
                        const bandCount = comparisonSignatures[0]?.spectrum.length || 0
                        const bandIndex = Math.round(
                          ((pointerX - 52) / 630) * (bandCount - 1)
                        )

                        setHoveredBand(
                          Math.max(0, Math.min(bandCount - 1, bandIndex))
                        )
                      }}
                      onMouseLeave={() => setHoveredBand(null)}
                    >
                      {chartYAxisTicks.map((tick) => (
                        <g key={tick.y}>
                          <line
                            x1="52"
                            y1={tick.y}
                            x2="682"
                            y2={tick.y}
                            className="signature-grid-line"
                          />
                          <text
                            x="44"
                            y={tick.y + 4}
                            textAnchor="end"
                            className="signature-axis-label"
                          >
                            {Number(tick.value.toPrecision(3)).toString()}
                          </text>
                        </g>
                      ))}

                      <line x1="52" y1="18" x2="52" y2="205" className="signature-axis" />
                      <line x1="52" y1="205" x2="682" y2="205" className="signature-axis" />

                      {chartSegmentsByPixel.map((pixelData) => (
                        <g key={`${pixelData.pixel.row}-${pixelData.pixel.column}`}>
                          {pixelData.segments.map((segment, segmentIndex) => (
                            <polyline
                              key={segmentIndex}
                              points={segment.map((point) => `${point.x},${point.y}`).join(' ')}
                              fill="none"
                              stroke={pixelData.color}
                              strokeWidth="2.5"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          ))}
                        </g>
                      ))}

                      {hoveredBand !== null && comparisonSignatures.length > 0 && (
                        <g className="signature-hover-overlay" pointerEvents="none">
                          <line
                            x1={52 + (
                              hoveredBand / Math.max(
                                comparisonSignatures[0].spectrum.length - 1, 1
                              )
                            ) * 630}
                            y1="35"
                            x2={52 + (
                              hoveredBand / Math.max(
                                comparisonSignatures[0].spectrum.length - 1, 1
                              )
                            ) * 630}
                            y2="205"
                            stroke="#e2e8f0"
                            strokeWidth="1"
                            strokeDasharray="4 4"
                          />

                          {comparisonSignatures.map((pixel, index) => {
                            const value = pixel.spectrum[hoveredBand]

                            if (value === null || !Number.isFinite(value)) {
                              return null
                            }

                            const x = 52 + (
                              hoveredBand / Math.max(pixel.spectrum.length - 1, 1)
                            ) * 630
                            const y = 205 - (
                              (value - chartMin) / chartRange
                            ) * 170

                            return (
                              <circle
                                key={`${pixel.row}-${pixel.column}`}
                                cx={x}
                                cy={y}
                                r="5"
                                fill={signatureColors[index % signatureColors.length]}
                                stroke="#ffffff"
                                strokeWidth="1.5"
                              />
                            )
                          })}

                          <rect
                            x={hoveredBand > comparisonSignatures[0].spectrum.length * 0.65
                              ? 465 : 62}
                            y="12"
                            width="205"
                            height={36 + comparisonSignatures.length * 19}
                            rx="7"
                            fill="#111827"
                            stroke="#64748b"
                            strokeWidth="1"
                          />
                          <text
                            x={hoveredBand > comparisonSignatures[0].spectrum.length * 0.65
                              ? 477 : 74}
                            y="29"
                            fill="#f8fafc"
                            fontSize="11"
                            fontWeight="bold"
                          >
                            Band {hoveredBand + 1} · Intensity
                          </text>

                          {comparisonSignatures.map((pixel, index) => {
                            const value = pixel.spectrum[hoveredBand]

                            return (
                              <text
                                key={`${pixel.row}-${pixel.column}-tooltip`}
                                x={hoveredBand > comparisonSignatures[0].spectrum.length * 0.65
                                  ? 477 : 74}
                                y={48 + index * 19}
                                fill={signatureColors[index % signatureColors.length]}
                                fontSize="10"
                              >
                                {`Pixel ${index + 1} (R${pixel.row}, C${pixel.column}): ${
                                  value !== null && Number.isFinite(value)
                                    ? value.toFixed(4)
                                    : 'No data'
                                }`}
                              </text>
                            )
                          })}
                        </g>
                      )}

                      <text x="52" y="228" className="signature-axis-label">
                        Band 1
                      </text>
                      <text x="682" y="228" textAnchor="end" className="signature-axis-label">
                        Band {comparisonSignatures[0]?.band_count || 0}
                      </text>
                      <text x="367" y="255" textAnchor="middle" className="signature-axis-label">
                        Band Index
                      </text>
                      <text
                        x="15"
                        y="112"
                        textAnchor="middle"
                        transform="rotate(-90 15 112)"
                        className="signature-axis-label"
                      >
                        Spectral Intensity
                      </text>
                    </svg>
                  ) : (
                    <p className="band-preview-caption">
                      Click the band preview to select pixels for spectral comparison.
                    </p>
                  )}
                </div>

                {comparisonSignatures.length > 0 && (
                  <div className="signature-chart-legend">
                    {chartSegmentsByPixel.map((pixelData, index) => (
                      <span key={`${pixelData.pixel.row}-${pixelData.pixel.column}`}>
                        <span
                          className="signature-pixel-color"
                          style={{ backgroundColor: pixelData.color }}
                        />
                        Pixel {index + 1} (R{pixelData.pixel.row}, C{pixelData.pixel.column})
                      </span>
                    ))}
                  </div>
                )}

                {comparisonSignatures.length > 0 && (
                  <div className="signature-statistics">
                    <div className="signature-statistics-header">
                      <h4>Spectral Signature Statistics</h4>
                      <p>Statistical analysis of selected pixel spectra</p>
                    </div>

                    <div className="signature-statistics-grid">
                      {signatureStatistics.map((stat) => (
                        <div
                          className="signature-statistics-card"
                          key={`${stat.pixel.row}-${stat.pixel.column}`}
                        >
                          <div className="signature-statistics-pixel">
                            <span
                              className="signature-pixel-color"
                              style={{
                                backgroundColor: signatureColors[
                                  stat.index % signatureColors.length
                                ],
                              }}
                            />
                            Pixel {stat.index + 1} (R{stat.pixel.row}, C{stat.pixel.column})
                          </div>

                          <div className="signature-statistics-values">
                            <div>
                              <span>Minimum</span>
                              <strong>{stat.min === null ? 'N/A' : stat.min.toFixed(4)}</strong>
                            </div>
                            <div>
                              <span>Maximum</span>
                              <strong>{stat.max === null ? 'N/A' : stat.max.toFixed(4)}</strong>
                            </div>
                            <div>
                              <span>Mean</span>
                              <strong>{stat.mean === null ? 'N/A' : stat.mean.toFixed(4)}</strong>
                            </div>
                            <div>
                              <span>Standard Deviation</span>
                              <strong>
                                {stat.standardDeviation === null
                                  ? 'N/A'
                                  : stat.standardDeviation.toFixed(4)}
                              </strong>
                            </div>
                          </div>

                          <p className="signature-similarity-samples">
                            {stat.count} valid spectral bands
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {comparisonSignatures.length >= 2 && (
                  <div className="signature-similarity">
                    <div className="signature-similarity-header">
                      <div>
                        <h4>Spectral Signature Similarity Analysis</h4>
                        <p>Pairwise comparison across common valid spectral bands</p>
                      </div>
                      <span>{signatureSimilarityPairs.length} comparisons</span>
                      <button
                        type="button"
                        onClick={downloadSignatureSimilarityCsv}
                        disabled={!signatureSimilarityPairs.length}
                      >
                        <Download size={14} />
                        Export Similarity CSV
                      </button>
                    </div>

                    <div className="signature-similarity-grid">
                      {signatureSimilarityPairs.map((pair) => (
                        <div
                          className="signature-similarity-card"
                          key={`${pair.firstPixel.row}-${pair.firstPixel.column}-${pair.secondPixel.row}-${pair.secondPixel.column}`}
                        >
                          <div className="signature-similarity-pair">
                            <span>
                              Pixel ({pair.firstPixel.row}, {pair.firstPixel.column})
                            </span>
                            <span>vs.</span>
                            <span>
                              Pixel ({pair.secondPixel.row}, {pair.secondPixel.column})
                            </span>
                          </div>

                          {pair.metrics ? (
                            <>
                              {(() => {
                                const classification = classifySpectralSimilarity(
                                  pair.metrics.spectralAngleDegrees
                                )
                                return (
                                  <div className={`signature-classification signature-classification-${classification.level}`}>
                                    <span>Classification</span>
                                    <strong>{classification.label}</strong>
                                  </div>
                                )
                              })()}
                              <div className="signature-similarity-metrics">
                                <div>
                                  <span>Cosine Similarity</span>
                                  <strong>
                                    {pair.metrics.cosineSimilarity === null
                                      ? 'N/A'
                                      : `${(pair.metrics.cosineSimilarity * 100).toFixed(2)}%`}
                                  </strong>
                                </div>
                                <div>
                                  <span>Spectral Angle</span>
                                  <strong>
                                    {pair.metrics.spectralAngleDegrees === null
                                      ? 'N/A'
                                      : `${pair.metrics.spectralAngleDegrees.toFixed(4)}°`}
                                  </strong>
                                </div>
                                <div>
                                  <span>Pearson Correlation</span>
                                  <strong>
                                    {pair.metrics.pearsonCorrelation === null
                                      ? 'N/A'
                                      : pair.metrics.pearsonCorrelation.toFixed(4)}
                                  </strong>
                                </div>
                                <div>
                                  <span>RMSE</span>
                                  <strong>{pair.metrics.rmse.toFixed(4)}</strong>
                                </div>
                              </div>
                              <p className="signature-similarity-samples">
                                Based on {pair.metrics.sampleCount} common valid bands
                              </p>
                            </>
                          ) : (
                            <p className="signature-similarity-unavailable">
                              Insufficient common valid bands for comparison.
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {comparisonSignatures.length > 0 && (
                  <p className="band-preview-caption">
                    {comparisonSignatures.reduce(
                      (total, pixel) => total + pixel.valid_bands, 0
                    )} valid band samples across selected pixels
                  </p>
                )}
              </div>
            </div>
          )}

          {bandError && !bandPreview && (
            <div className="upload-error">
              <AlertCircle size={17} />
              <span>{bandError}</span>
            </div>
          )}

          {bandPreview && bandPreview.band_count < 2 && (
            <p className="band-preview-caption">
              Band comparison requires at least two spectral bands.
            </p>
          )}

          {bandPreview && bandPreview.band_count >= 2 && (
            <div className="band-comparison">
              <div className="band-comparison-header">
                <div>
                  <h4>Spectral Band Comparison</h4>
                  <p>Compare two spectral bands and analyze their differences</p>
                </div>
              </div>

              <div className="comparison-controls">
                <label>
                  First Band
                  <select
                    value={compareBandA}
                    onChange={(event) => {
                      setCompareBandA(Number(event.target.value))
                      setComparison(null)
                      setComparisonError('')
                    }}
                    disabled={comparisonLoading}
                  >
                    {Array.from(
                      { length: bandPreview.band_count },
                      (_, index) => (
                        <option key={index} value={index}>
                          Band {index + 1}
                        </option>
                      )
                    )}
                  </select>
                </label>

                <label>
                  Second Band
                  <select
                    value={compareBandB}
                    onChange={(event) => {
                      setCompareBandB(Number(event.target.value))
                      setComparison(null)
                      setComparisonError('')
                    }}
                    disabled={comparisonLoading}
                  >
                    {Array.from(
                      { length: bandPreview.band_count },
                      (_, index) => (
                        <option key={index} value={index}>
                          Band {index + 1}
                        </option>
                      )
                    )}
                  </select>
                </label>

                <button
                  className="upload-browse-button"
                  type="button"
                  onClick={fetchBandComparison}
                  disabled={comparisonLoading || compareBandA === compareBandB}
                >
                  {comparisonLoading ? (
                    <>
                      <LoaderCircle size={16} className="upload-spinner" />
                      Comparing...
                    </>
                  ) : (
                    'Compare Bands'
                  )}
                </button>
              </div>

              {compareBandA === compareBandB && (
                <p className="band-error">
                  Select two different bands to perform a comparison.
                </p>
              )}

              {comparisonError && (
                <p className="band-error">
                  <AlertCircle size={15} />
                  {comparisonError}
                </p>
              )}

              {comparison && (
                <>
                  <div className="comparison-preview-grid">
                    <div className="comparison-preview-card">
                      <h5>Band {comparison.band_a.band_index + 1}</h5>
                      <div className="band-image-frame">
                        <canvas
                          ref={compareCanvasARef}
                          aria-label={`Preview of band ${comparison.band_a.band_index + 1}`}
                        />
                      </div>
                      <div className="comparison-stat-list">
                        <span>Mean: {comparison.band_a.statistics.mean?.toFixed(4) ?? 'N/A'}</span>
                        <span>Std: {comparison.band_a.statistics.std?.toFixed(4) ?? 'N/A'}</span>
                        <span>Min: {comparison.band_a.statistics.min?.toFixed(4) ?? 'N/A'}</span>
                        <span>Max: {comparison.band_a.statistics.max?.toFixed(4) ?? 'N/A'}</span>
                      </div>
                    </div>

                    <div className="comparison-preview-card">
                      <h5>Band {comparison.band_b.band_index + 1}</h5>
                      <div className="band-image-frame">
                        <canvas
                          ref={compareCanvasBRef}
                          aria-label={`Preview of band ${comparison.band_b.band_index + 1}`}
                        />
                      </div>
                      <div className="comparison-stat-list">
                        <span>Mean: {comparison.band_b.statistics.mean?.toFixed(4) ?? 'N/A'}</span>
                        <span>Std: {comparison.band_b.statistics.std?.toFixed(4) ?? 'N/A'}</span>
                        <span>Min: {comparison.band_b.statistics.min?.toFixed(4) ?? 'N/A'}</span>
                        <span>Max: {comparison.band_b.statistics.max?.toFixed(4) ?? 'N/A'}</span>
                      </div>
                    </div>
                  </div>

                  <div className="comparison-difference">
                    <h5>Difference Analysis</h5>
                    <div className="comparison-difference-grid">
                      <div>
                        <span>Mean Difference</span>
                        <strong>
                          {comparison.difference_statistics.mean_difference?.toFixed(4) ?? 'N/A'}
                        </strong>
                      </div>
                      <div>
                        <span>Mean Absolute Difference</span>
                        <strong>
                          {comparison.difference_statistics.mean_absolute_difference?.toFixed(4) ?? 'N/A'}
                        </strong>
                      </div>
                      <div>
                        <span>Maximum Absolute Difference</span>
                        <strong>
                          {comparison.difference_statistics.max_absolute_difference?.toFixed(4) ?? 'N/A'}
                        </strong>
                      </div>
                      <div>
                        <span>Compared Pixels</span>
                        <strong>
                          {comparison.difference_statistics.valid_pixels}
                        </strong>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          <div className="variance-visualization">
            <div className="variance-heading">
              <span>PCA Information Retained</span>
              <strong>{(result.explained_variance * 100).toFixed(2)}%</strong>
            </div>
            <div className="variance-track">
              <div
                className="variance-fill"
                style={{
                  width: `${Math.min(Math.max(result.explained_variance * 100, 0), 100)}%`,
                }}
              />
            </div>
            <span className="variance-caption">
              Explained variance captured by the reduced spectral representation
            </span>
          </div>

          <div className="pca-component-analysis">
            <div className="pca-component-header">
              <h4>Component-wise Variance</h4>
              <span>
                Cumulative: {(result.cumulative_variance_ratio?.at(-1) * 100 || 0).toFixed(2)}%
              </span>
            </div>

            <div className="pca-component-chart">
              {result.explained_variance_ratio?.map((variance, index) => (
                <div className="pca-component-row" key={index}>
                  <div className="pca-component-label">
                    <strong>PC{index + 1}</strong>
                    <span>{(variance * 100).toFixed(2)}%</span>
                  </div>

                  <div className="pca-component-track">
                    <div
                      className="pca-component-fill"
                      style={{ width: `${Math.min(variance * 100, 100)}%` }}
                    />
                  </div>

                  <div className="pca-cumulative-label">
                    Cumulative: {(result.cumulative_variance_ratio?.[index] * 100 || 0).toFixed(2)}%
                  </div>
                </div>
              ))}
            </div>
          </div>

          <h4>Spectral Feature Analysis</h4>

          <div className="feature-summary">
            {Object.entries(result.feature_summary).map(([name, values]) => (
              <div className="feature-summary-item" key={name}>
                <strong>{name.replaceAll('_', ' ')}</strong>
                <span>
                  Mean: {values.mean.toFixed(4)} · Min: {values.min.toFixed(4)} · Max: {values.max.toFixed(4)}
                </span>
              </div>
            ))}
          </div>

          <div className="dataset-download-actions">
            <button
              className="upload-browse-button"
              type="button"
              onClick={downloadFeatureCsv}
              disabled={exporting}
            >
              {exporting ? (
                <>
                  <LoaderCircle size={16} className="upload-spinner" />
                  Exporting CSV...
                </>
              ) : (
                <>
                  <Download size={16} />
                  Download Feature CSV
                </>
              )}
            </button>

            <button
              className="upload-browse-button"
              type="button"
              onClick={downloadPcaReport}
            >
              <Download size={16} />
              Download PCA Report
            </button>
          </div>
        </div>
      )}

      <div className="upload-footer">
        <span>
          <CheckCircle2 size={14} /> Backend processing enabled
        </span>
        <span>FastAPI · PCA · Spectral Analysis</span>
      </div>
    </section>
  )
}
