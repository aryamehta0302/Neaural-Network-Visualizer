/**
 * ===========================================================================
 * MNIST Neural Network Visualizer - JavaScript (Optimized)
 * 
 * This script handles:
 * 1. Drawing canvas for user input
 * 2. Communication with the Flask backend
 * 3. Neural network visualization (optimized for performance)
 * 4. Probability bar chart updates
 * ===========================================================================
 */

// ===========================================================================
// CONFIGURATION
// ===========================================================================

const CONFIG = {
    // Network architecture
    layers: [
        { name: 'input', neurons: 784, display: 20 },   // Show 20 of 784
        { name: 'hidden1', neurons: 128, display: 12 }, // Show 12 of 128
        { name: 'hidden2', neurons: 64, display: 8 },   // Show 8 of 64
        { name: 'output', neurons: 10, display: 10 }    // Show all 10
    ],

    // Colors
    colors: {
        neuronDefault: '#3f3f5f',
        neuronActive: '#fbbf24',
        weightPositive: '#22c55e',
        weightNegative: '#f472b6',
        background: 'rgba(0, 0, 0, 0.4)'
    },

    // Drawing settings
    brushSize: 20,
    brushColor: '#ffffff'
};

// ===========================================================================
// GLOBAL STATE
// ===========================================================================

let isDrawing = false;
let lastX = 0;
let lastY = 0;
let currentActivations = null;
let connectionPatterns = null; // Pre-computed connection patterns
let predictTimeout = null; // Debounce timer

// ===========================================================================
// INITIALIZATION
// ===========================================================================

document.addEventListener('DOMContentLoaded', () => {
    initDrawingCanvas();
    initNetworkCanvas();
    initProbabilityBars();
    initButtons();

    // Pre-compute connection patterns for smooth rendering
    precomputeConnections();

    // Draw the initial (inactive) network
    drawNetwork(null);
});

/**
 * Pre-compute which connections to draw to avoid randomness during render.
 * This eliminates flickering and improves performance.
 */
function precomputeConnections() {
    connectionPatterns = [];
    const layers = CONFIG.layers;

    for (let i = 0; i < layers.length - 1; i++) {
        const fromCount = layers[i].display;
        const toCount = layers[i + 1].display;
        const connections = [];

        // Create deterministic connection pattern (every neuron connects to ~3 neurons)
        for (let from = 0; from < fromCount; from++) {
            for (let to = 0; to < toCount; to++) {
                // Use deterministic pattern based on indices
                const shouldConnect = (from + to) % 3 === 0 ||
                    (from % 2 === 0 && to % 2 === 0);
                if (shouldConnect) {
                    // Determine weight sign based on position (deterministic)
                    const isPositive = (from * 7 + to * 13) % 10 > 4;
                    connections.push({ from, to, isPositive });
                }
            }
        }
        connectionPatterns.push(connections);
    }
}

// ===========================================================================
// DRAWING CANVAS
// ===========================================================================

/**
 * Initialize the drawing canvas with mouse/touch event handlers.
 */
function initDrawingCanvas() {
    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');

    // Set initial state
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = CONFIG.brushColor;
    ctx.lineWidth = CONFIG.brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Mouse events
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseout', stopDrawing);

    // Touch events for mobile
    canvas.addEventListener('touchstart', handleTouchStart, { passive: false });
    canvas.addEventListener('touchmove', handleTouchMove, { passive: false });
    canvas.addEventListener('touchend', stopDrawing);
}

function startDrawing(e) {
    isDrawing = true;
    const { x, y } = getCanvasCoords(e);
    lastX = x;
    lastY = y;

    // Draw a dot for single clicks
    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');
    ctx.beginPath();
    ctx.arc(x, y, CONFIG.brushSize / 2, 0, Math.PI * 2);
    ctx.fillStyle = CONFIG.brushColor;
    ctx.fill();

    // Update pixel preview
    updatePixelPreview();
}

function draw(e) {
    if (!isDrawing) return;
    e.preventDefault();

    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');
    const { x, y } = getCanvasCoords(e);

    // Draw line from last position to current
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();

    lastX = x;
    lastY = y;

    // Update pixel preview (throttled)
    updatePixelPreview();
}

function stopDrawing() {
    if (isDrawing) {
        isDrawing = false;
        // Debounce prediction to avoid multiple rapid calls
        clearTimeout(predictTimeout);
        predictTimeout = setTimeout(predict, 150);
    }
}

function handleTouchStart(e) {
    e.preventDefault();
    const touch = e.touches[0];
    const mouseEvent = new MouseEvent('mousedown', {
        clientX: touch.clientX,
        clientY: touch.clientY
    });
    startDrawing(mouseEvent);
}

function handleTouchMove(e) {
    e.preventDefault();
    const touch = e.touches[0];
    const mouseEvent = new MouseEvent('mousemove', {
        clientX: touch.clientX,
        clientY: touch.clientY
    });
    draw(mouseEvent);
}

function getCanvasCoords(e) {
    const canvas = document.getElementById('drawingCanvas');
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    return {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY
    };
}

// ===========================================================================
// PIXEL PREVIEW (What the AI sees)
// ===========================================================================

let previewTimeout = null;

/**
 * Update the 28x28 pixel preview showing what the neural network will see.
 */
function updatePixelPreview() {
    // Throttle preview updates for performance
    if (previewTimeout) return;

    previewTimeout = setTimeout(() => {
        const drawingCanvas = document.getElementById('drawingCanvas');
        const pixelCanvas = document.getElementById('pixelCanvas');
        const ctx = pixelCanvas.getContext('2d');

        // Disable image smoothing for pixelated look
        ctx.imageSmoothingEnabled = false;

        // Clear and redraw
        ctx.clearRect(0, 0, pixelCanvas.width, pixelCanvas.height);

        // Create temporary canvas for 28x28
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = 28;
        tempCanvas.height = 28;
        const tempCtx = tempCanvas.getContext('2d');

        // Draw scaled down version
        tempCtx.drawImage(drawingCanvas, 0, 0, 28, 28);

        // Draw scaled up for preview
        ctx.drawImage(tempCanvas, 0, 0, 28, 28, 0, 0, pixelCanvas.width, pixelCanvas.height);

        previewTimeout = null;
    }, 32); // ~30fps max
}

// ===========================================================================
// NEURAL NETWORK VISUALIZATION (Optimized)
// ===========================================================================

let networkCanvasWidth = 0;
let networkCanvasHeight = 0;

/**
 * Initialize the network visualization canvas.
 */
function initNetworkCanvas() {
    const canvas = document.getElementById('networkCanvas');
    const rect = canvas.getBoundingClientRect();

    // Set canvas resolution to match display size
    const dpr = Math.min(window.devicePixelRatio || 1, 2); // Cap at 2x for performance
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;

    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    // Store dimensions for drawing
    networkCanvasWidth = rect.width;
    networkCanvasHeight = rect.height;
}

/**
 * Draw the neural network with current activations (optimized).
 */
function drawNetwork(activations) {
    const canvas = document.getElementById('networkCanvas');
    const ctx = canvas.getContext('2d');
    const width = networkCanvasWidth || 550;
    const height = networkCanvasHeight || 380;

    // Clear canvas
    ctx.fillStyle = CONFIG.colors.background;
    ctx.fillRect(0, 0, width, height);

    // Calculate positions for each layer
    const layers = CONFIG.layers;
    const layerSpacing = width / (layers.length + 1);
    const layerPositions = [];

    // Calculate neuron positions for each layer
    for (let i = 0; i < layers.length; i++) {
        const layer = layers[i];
        const x = layerSpacing * (i + 1);
        const displayNeurons = layer.display;
        const neuronSpacing = (height - 60) / (displayNeurons + 1);

        const neurons = [];
        for (let j = 0; j < displayNeurons; j++) {
            neurons.push({
                x: x,
                y: 30 + neuronSpacing * (j + 1),
                activation: 0
            });
        }

        layerPositions.push({
            name: layer.name,
            totalNeurons: layer.neurons,
            displayNeurons: displayNeurons,
            neurons: neurons
        });
    }

    // Update activations if provided
    if (activations) {
        updateNeuronActivations(layerPositions, activations);
    }

    // Draw connections (using pre-computed patterns)
    drawConnections(ctx, layerPositions);

    // Draw neurons on top
    drawNeurons(ctx, layerPositions);

    // Draw layer labels
    drawLayerLabels(ctx, layerPositions, height);
}

/**
 * Update neuron activation values from model output.
 */
function updateNeuronActivations(layerPositions, activations) {
    for (const layer of layerPositions) {
        if (activations[layer.name]) {
            const acts = activations[layer.name];

            for (let i = 0; i < layer.displayNeurons; i++) {
                if (layer.name === 'input') {
                    // Sample from input in a grid pattern
                    const row = Math.floor(i / 5) * 5 + 2;
                    const col = (i % 5) * 5 + 2;
                    const idx = row * 28 + col;
                    if (idx < acts.length) {
                        const val = acts[idx];
                        layer.neurons[i].activation = Math.max(0, Math.min(1, (val + 0.5) / 3));
                    }
                } else if (layer.name === 'output') {
                    layer.neurons[i].activation = acts[i];
                } else {
                    const sampleIdx = Math.floor(i * (acts.length / layer.displayNeurons));
                    layer.neurons[i].activation = Math.min(1, Math.max(0, acts[sampleIdx]));
                }
            }
        }
    }
}

/**
 * Draw connections between layers (optimized with pre-computed patterns).
 */
function drawConnections(ctx, layerPositions) {
    if (!connectionPatterns) return;

    for (let i = 0; i < layerPositions.length - 1; i++) {
        const fromLayer = layerPositions[i];
        const toLayer = layerPositions[i + 1];
        const connections = connectionPatterns[i];

        for (const conn of connections) {
            const fromNeuron = fromLayer.neurons[conn.from];
            const toNeuron = toLayer.neurons[conn.to];

            if (!fromNeuron || !toNeuron) continue;

            // Calculate connection strength based on activations
            const strength = fromNeuron.activation * toNeuron.activation;

            if (strength < 0.01) {
                // Draw dim connection for inactive neurons
                ctx.strokeStyle = 'rgba(100, 100, 150, 0.15)';
                ctx.lineWidth = 0.5;
            } else {
                if (conn.isPositive) {
                    const alpha = Math.min(0.7, strength * 1.5 + 0.1);
                    ctx.strokeStyle = `rgba(34, 197, 94, ${alpha})`;
                } else {
                    const alpha = Math.min(0.7, strength * 1.5 + 0.1);
                    ctx.strokeStyle = `rgba(244, 114, 182, ${alpha})`;
                }
                ctx.lineWidth = Math.max(0.5, strength * 2.5);
            }

            ctx.beginPath();
            ctx.moveTo(fromNeuron.x, fromNeuron.y);
            ctx.lineTo(toNeuron.x, toNeuron.y);
            ctx.stroke();
        }
    }
}

/**
 * Draw neurons as circles with activation-based coloring.
 */
function drawNeurons(ctx, layerPositions) {
    for (const layer of layerPositions) {
        for (let i = 0; i < layer.neurons.length; i++) {
            const neuron = layer.neurons[i];
            const radius = layer.name === 'output' ? 16 : 7;
            const activation = neuron.activation || 0;

            // Glow effect for active neurons
            if (activation > 0.15) {
                const gradient = ctx.createRadialGradient(
                    neuron.x, neuron.y, 0,
                    neuron.x, neuron.y, radius * 1.8
                );
                gradient.addColorStop(0, `rgba(251, 191, 36, ${activation * 0.6})`);
                gradient.addColorStop(1, 'rgba(251, 191, 36, 0)');

                ctx.fillStyle = gradient;
                ctx.beginPath();
                ctx.arc(neuron.x, neuron.y, radius * 1.8, 0, Math.PI * 2);
                ctx.fill();
            }

            // Neuron body
            const brightness = Math.floor(63 + activation * 192);
            ctx.fillStyle = `rgb(${brightness}, ${Math.floor(63 + activation * 128)}, ${Math.floor(95 + activation * 100)})`;

            ctx.beginPath();
            ctx.arc(neuron.x, neuron.y, radius, 0, Math.PI * 2);
            ctx.fill();

            // Border
            ctx.strokeStyle = activation > 0.4 ? '#fbbf24' : 'rgba(255, 255, 255, 0.25)';
            ctx.lineWidth = activation > 0.4 ? 2 : 1;
            ctx.stroke();

            // Output layer: show digit labels
            if (layer.name === 'output') {
                ctx.fillStyle = activation > 0.4 ? '#000' : '#fff';
                ctx.font = 'bold 11px Inter, sans-serif';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(i.toString(), neuron.x, neuron.y);
            }
        }
    }
}

/**
 * Draw labels for each layer.
 */
function drawLayerLabels(ctx, layerPositions, height) {
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';

    const labels = ['Input', 'Conv 1', 'Conv 2', 'Output'];
    const sizes = ['(28×28)', '(32ch)', '(64ch)', '(10)'];

    for (let i = 0; i < layerPositions.length; i++) {
        const layer = layerPositions[i];
        const x = layer.neurons[0].x;

        ctx.fillStyle = '#ffffff';
        ctx.fillText(labels[i], x, height - 28);
        ctx.fillStyle = '#71717a';
        ctx.font = '10px Inter, sans-serif';
        ctx.fillText(sizes[i], x, height - 14);
        ctx.font = '11px Inter, sans-serif';
    }
}

// ===========================================================================
// PROBABILITY BARS
// ===========================================================================

/**
 * Initialize the probability bar chart for all 10 digits.
 */
function initProbabilityBars() {
    const container = document.getElementById('probabilityBars');
    container.innerHTML = '';

    for (let i = 0; i < 10; i++) {
        const row = document.createElement('div');
        row.className = 'probability-row';
        row.innerHTML = `
            <span class="probability-label">${i}</span>
            <div class="probability-bar-container">
                <div class="probability-bar" id="bar-${i}" style="width: 2px;"></div>
            </div>
            <span class="probability-value" id="value-${i}">0%</span>
        `;
        container.appendChild(row);
    }
}

/**
 * Update the probability bars with new predictions.
 */
function updateProbabilityBars(probabilities, prediction) {
    for (let i = 0; i < 10; i++) {
        const bar = document.getElementById(`bar-${i}`);
        const value = document.getElementById(`value-${i}`);
        const prob = probabilities[i] * 100;

        bar.style.width = `${Math.max(2, prob)}%`;
        value.textContent = `${prob.toFixed(1)}%`;

        // Highlight the predicted digit
        if (i === prediction) {
            bar.classList.add('highlighted');
        } else {
            bar.classList.remove('highlighted');
        }
    }

    // Update the big prediction display
    const predictedDigit = document.getElementById('predictedDigit');
    predictedDigit.textContent = prediction;
    predictedDigit.style.transform = 'scale(1.05)';
    setTimeout(() => {
        predictedDigit.style.transform = 'scale(1)';
    }, 150);
}

// ===========================================================================
// BUTTONS & CONTROLS
// ===========================================================================

/**
 * Initialize button click handlers.
 */
function initButtons() {
    document.getElementById('clearBtn').addEventListener('click', clearCanvas);
    document.getElementById('predictBtn').addEventListener('click', predict);
}

/**
 * Clear the drawing canvas and reset predictions.
 */
function clearCanvas() {
    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');

    // Clear with black background
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Reset pixel preview
    updatePixelPreview();

    // Reset network visualization
    currentActivations = null;
    drawNetwork(null);

    // Reset probability bars
    for (let i = 0; i < 10; i++) {
        const bar = document.getElementById(`bar-${i}`);
        const value = document.getElementById(`value-${i}`);
        bar.style.width = '2px';
        bar.classList.remove('highlighted');
        value.textContent = '0%';
    }

    // Reset prediction display
    document.getElementById('predictedDigit').textContent = '?';
}

// ===========================================================================
// API COMMUNICATION
// ===========================================================================

let isPredicting = false;

/**
 * Send the drawing to the server for prediction.
 */
async function predict() {
    if (isPredicting) return;
    isPredicting = true;

    const canvas = document.getElementById('drawingCanvas');

    // Convert canvas to base64 PNG
    const imageData = canvas.toDataURL('image/png');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });

        if (!response.ok) {
            throw new Error('Prediction failed');
        }

        const result = await response.json();

        if (result.error) {
            console.error('Server error:', result.error);
            return;
        }

        // Update visualizations
        currentActivations = result.activations;
        drawNetwork(currentActivations);
        updateProbabilityBars(result.probabilities, result.prediction);

    } catch (error) {
        console.error('Error during prediction:', error);
    } finally {
        isPredicting = false;
    }
}

// ===========================================================================
// RESPONSIVE HANDLING
// ===========================================================================

let resizeTimeout = null;

window.addEventListener('resize', () => {
    // Debounce resize handling
    clearTimeout(resizeTimeout);
    resizeTimeout = setTimeout(() => {
        initNetworkCanvas();
        drawNetwork(currentActivations);
    }, 200);
});
