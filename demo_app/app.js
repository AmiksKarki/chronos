// Application State
const state = {
	allData: null,
	testData: null,
	demoData: [],
	currentDay: null,
	predictions: [],
	actualPrices: [],
	predictedPrices: [],
	dates: [],
	directionPredictions: [],
	pendingActualPrices: [],
	modelLoaded: false,
	hasSentiment: false,
	selectedTicker: null,
	minDemoWindow: 1,
};

// Initialize the application
async function init() {
	console.log("Initializing application...");
	showLoading(true);

	try {
		// Load test data
		await loadTestData();

		// Load model
		await loadModel();

		// Populate ticker select
		populateTickerSelect();

		// Initialize demo state
		initializeDemoState();

		// Render initial chart
		renderChart();

		// Setup event listeners
		setupEventListeners();

		// Check if prediction is needed
		await checkAndMakePrediction();

		showLoading(false);
	} catch (error) {
		console.error("Initialization error:", error);
		showError("Failed to initialize application: " + error.message);
		showLoading(false);
	}
}

// Load test data from backend
async function loadTestData() {
	try {
		const response = await fetch(`/api/data/test`);
		const data = await response.json();
		if (!response.ok) {
			throw new Error(
				data.error + (data.traceback ? `\n${data.traceback}` : "")
			);
		}

		state.allData = data.data;
		state.hasSentiment = data.has_sentiment;

		console.log(
			`Loaded ${state.allData.length} days of test data for all tickers`
		);
	} catch (error) {
		console.error("Error loading test data:", error);
		throw error;
	}
}

// Load model
async function loadModel() {
	updateModelStatus("loading", "Loading model...");

	try {
		const modelSelect = document.getElementById("modelSelect");
		const modelType = modelSelect.value;

		// Load model config for LSTM
		if (modelType === "lstm") {
			const configResp = await fetch("/api/model/config");
			const config = await configResp.json();
			if (config.success) {
				state.minDemoWindow = config.minDemoWindow;
			}
		} else state.minDemoWindow = 1;

		const response = await fetch(`/api/model/load`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ model_type: modelType }),
		});

		if (!response.ok) throw new Error("Failed to load model");

		const data = await response.json();
		state.modelLoaded = data.success;

		if (state.modelLoaded) {
			updateModelStatus("success", "✅ Model loaded successfully!");
		} else {
			throw new Error(data.error || "Unknown error");
		}
	} catch (error) {
		console.error("Error loading model:", error);
		updateModelStatus("error", "❌ Failed to load model");
		state.modelLoaded = false;
		throw error;
	}
}

// Populate ticker select dropdown
function populateTickerSelect() {
	const tickers = [...new Set(state.allData.map((d) => d.ticker))];
	const select = document.getElementById("tickerSelect");
	select.innerHTML = "";

	tickers.forEach((ticker) => {
		const option = document.createElement("option");
		option.value = ticker;
		option.textContent = ticker;
		select.appendChild(option);
	});

	state.selectedTicker = tickers[0];
	select.value = state.selectedTicker;
}

// Filter data for selected ticker
function filterDataForTicker() {
	state.testData = state.allData.filter(
		(d) => d.ticker === state.selectedTicker
	);
	console.log(
		`Filtered data for ${state.selectedTicker}, ${state.testData.length} records found.`
	);
}

function initializeDemoState() {
	filterDataForTicker();
	const initialDays = Math.min(state.minDemoWindow, state.testData.length - 10);
	state.demoData = state.testData.slice(0, initialDays);
	state.currentDay = initialDays;
	updateInfoDisplay();
}

// Check if prediction is needed and make it
async function checkAndMakePrediction() {
	if (!state.modelLoaded) return;

	const expectedPredictions = Math.max(
		0,
		state.demoData.length - state.minDemoWindow
	);
	const shouldPredict =
		state.demoData.length < state.testData.length &&
		state.predictions.length <= expectedPredictions;

	if (shouldPredict) {
		await makePrediction();
	}

	// Enable buttons if we have predictions
	if (
		state.predictions.length > 0 &&
		state.currentDay < state.testData.length
	) {
		enableButtons(true);
	}
}

// Make prediction for next day
async function makePrediction() {
	try {
		const response = await fetch(`api/predict`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({
				data: state.demoData,
				has_sentiment: state.hasSentiment,
				model_type: document.getElementById("modelSelect").value,
			}),
		});

		if (!response.ok) throw new Error("Prediction failed");

		const result = await response.json();
		const prediction = result.prediction;

		// Get next day data
		const nextDayIdx = state.demoData.length;
		const nextDayData = state.testData[nextDayIdx];
		const nextDate = nextDayData.date;

		// Convert prediction (returns) to price
		const currentPrice = state.demoData[state.demoData.length - 1].close;
		const predictedPrice = currentPrice * (1 + prediction);

		// Store results
		state.predictions.push(prediction);
		state.predictedPrices.push(predictedPrice);
		state.dates.push(nextDate);
		state.pendingActualPrices.push(nextDayData.close);

		// Update chart
		renderChart();

		console.log("Prediction made:", predictedPrice);
	} catch (error) {
		console.error("Error making prediction:", error);
		showError("Failed to make prediction: " + error.message);
	}
}

// Handle UP button click
async function handleUpClick() {
	await handleDirectionPrediction("up");
}

// Handle DOWN button click
async function handleDownClick() {
	await handleDirectionPrediction("down");
}

// Handle direction prediction
async function handleDirectionPrediction(userPrediction) {
	enableButtons(false);

	const latestIdx = state.predictions.length - 1;
	const currentPrice = state.demoData[state.demoData.length - 1].close;
	const actualPrice = state.pendingActualPrices[0];

	const actualDirection = actualPrice > currentPrice ? "up" : "down";
	const isCorrect = userPrediction === actualDirection;

	// Calculate AI prediction
	const predictedPrice = state.predictedPrices[latestIdx];
	const aiDirection = predictedPrice > currentPrice ? "up" : "down";
	const aiCorrect = aiDirection === actualDirection;

	// Store result
	state.directionPredictions.push({
		prediction: userPrediction,
		actual: actualDirection,
		correct: isCorrect,
		aiPrediction: aiDirection,
		aiCorrect: aiCorrect,
	});

	// Update scores
	updateScores();

	// Advance to next day
	await advanceToNextDay();
}

// Handle Next Day button click
async function handleNextDay() {
	enableButtons(false);
	await advanceToNextDay();
}

// Advance to next day
async function advanceToNextDay() {
	if (state.currentDay >= state.testData.length) return;

	// Add predicted day to demo data
	const nextDayIdx = state.demoData.length;
	const nextDayData = state.testData[nextDayIdx];
	state.demoData.push(nextDayData);

	// Reveal actual price
	if (state.pendingActualPrices.length > 0) {
		const actualPrice = state.pendingActualPrices.shift();
		state.actualPrices.push(actualPrice);
	}

	state.currentDay++;
	updateInfoDisplay();

	// Update chart
	renderChart();

	// Check for next prediction
	await checkAndMakePrediction();
}

// Reset demo
async function handleReset(isSwitchingTicker = false) {
	if (
		!isSwitchingTicker &&
		!confirm("Are you sure you want to reset the demo?")
	) {
		return;
	}

	// Reset state
	initializeDemoState(); // This will re-filter and slice the data
	state.predictions = [];
	state.actualPrices = [];
	state.predictedPrices = [];
	state.dates = [];
	state.directionPredictions = [];
	state.pendingActualPrices = [];

	// Reset UI
	updateInfoDisplay();
	updateScores();
	enableButtons(false);

	// Re-render chart
	renderChart();

	// Make initial prediction
	await checkAndMakePrediction();
}

// Render Plotly chart
function renderChart() {
	const traces = [];

	// Historical data: up to the last day before predictions, plus connect to first actual price
	const initialDays = state.demoData.length - state.predictions.length;
	let histDates = state.demoData.slice(0, initialDays).map((d) => d.date);
	let histPrices = state.demoData.slice(0, initialDays).map((d) => d.close);

	// If there is at least one prediction, connect the last blue point to the first green dot
	if (state.dates.length > 0 && state.actualPrices.length > 0) {
		histDates = [...histDates, state.dates[0]];
		histPrices = [...histPrices, state.actualPrices[0]];
	}

	if (histDates.length > 0) {
		traces.push({
			x: histDates,
			y: histPrices,
			mode: "lines",
			name: `Historical Data (${state.selectedTicker})`,
			line: { color: "#1f77b4", width: 2 },
		});
	}

	// Actual prices
	if (state.dates.length > 0 && state.actualPrices.length > 0) {
		traces.push({
			x: state.dates.slice(0, state.actualPrices.length),
			y: state.actualPrices,
			mode: "lines+markers",
			name: "Actual Prices",
			line: { color: "#2ca02c", width: 3 },
			marker: { size: 6, symbol: "square", color: "#2ca02c" },
		});
	}

	// Predicted prices
	if (state.dates.length > 0 && state.predictedPrices.length > 0) {
		if (state.predictedPrices.length === 1) {
			// Single prediction - isolated dot
			traces.push({
				x: [state.dates[0]],
				y: [state.predictedPrices[0]],
				mode: "markers",
				name: "LSTM Predictions",
				marker: { size: 8, symbol: "triangle-up", color: "#d62728" },
			});
		} else {
			// Multiple predictions - connect all but last
			const connectedDates = state.dates.slice(0, -1);
			const connectedPrices = state.predictedPrices.slice(0, -1);
			const latestDate = state.dates[state.dates.length - 1];
			const latestPrice =
				state.predictedPrices[state.predictedPrices.length - 1];

			traces.push({
				x: connectedDates,
				y: connectedPrices,
				mode: "lines+markers",
				name: "LSTM Predictions",
				line: { color: "#d62728", width: 1.5 },
				marker: { size: 6, symbol: "triangle-up", color: "#d62728" },
			});

			traces.push({
				x: [latestDate],
				y: [latestPrice],
				mode: "markers",
				name: "Latest Prediction",
				marker: { size: 8, symbol: "triangle-up", color: "#d62728" },
				showlegend: false,
			});
		}
	}

	// Add vertical soft lines for every prediction date
	const shapes = (state.dates || []).map((date) => ({
		type: "line",
		xref: "x",
		yref: "paper",
		x0: date,
		x1: date,
		y0: 0,
		y1: 1,
		line: {
			color: "rgba(200,200,255,0.18)",
			width: 1,
			dash: "dot",
		},
	}));

	const layout = {
		title: "",
		template: "plotly_dark",
		paper_bgcolor: "rgba(0,0,0,0)",
		plot_bgcolor: "rgba(0,0,0,0)",
		xaxis: {
			title: "Date",
			gridcolor: "rgba(255,255,255,0.1)",
			color: "#ffffff",
		},
		yaxis: {
			title: "Price ($)",
			gridcolor: "rgba(255,255,255,0.1)",
			color: "#ffffff",
		},
		legend: {
			orientation: "h",
			yanchor: "top",
			y: -0.12,
			xanchor: "center",
			x: 0.5,
			font: { color: "#ffffff" },
		},
		margin: { t: 20, b: 60, l: 60, r: 20 },
		font: { color: "#ffffff" },
		shapes: shapes,
	};

	const config = {
		responsive: true,
		displayModeBar: true,
		displaylogo: false,
	};

	Plotly.newPlot("chart", traces, layout, config);
}

// Update model status indicator
function updateModelStatus(status, message) {
	const indicator = document.querySelector(".status-indicator");
	const text = document.querySelector(".status-text");

	indicator.className = "status-indicator " + status;
	text.textContent = message;
}

// Update info display
function updateInfoDisplay() {
	document.getElementById(
		"currentDay"
	).textContent = `Day: ${state.currentDay}`;
	document.getElementById(
		"totalPredictions"
	).textContent = `Predictions: ${state.predictions.length}`;
}

// Update scores display
function updateScores() {
	if (state.directionPredictions.length === 0) return;

	const latest =
		state.directionPredictions[state.directionPredictions.length - 1];
	const userCorrect = state.directionPredictions.filter(
		(p) => p.correct
	).length;
	const aiCorrect = state.directionPredictions.filter(
		(p) => p.aiCorrect
	).length;
	const total = state.directionPredictions.length;

	// User score
	document.getElementById("userScore").textContent = `${userCorrect}/${total}`;
	document.getElementById("userPercent").textContent = `${(
		(userCorrect / total) *
		100
	).toFixed(1)}%`;

	const userResult = document.getElementById("userResult");
	userResult.textContent = latest.correct ? "✓ CORRECT!" : "✗ WRONG!";
	userResult.className =
		"score-result " + (latest.correct ? "correct" : "wrong");

	// AI score
	document.getElementById("aiScore").textContent = `${aiCorrect}/${total}`;
	document.getElementById("aiPercent").textContent = `${(
		(aiCorrect / total) *
		100
	).toFixed(1)}%`;

	const aiResult = document.getElementById("aiResult");
	aiResult.textContent = latest.aiCorrect ? "✓ CORRECT!" : "✗ WRONG!";
	aiResult.className =
		"score-result " + (latest.aiCorrect ? "correct" : "wrong");
}

// Show/hide scores section
function showScores() {
	document.getElementById("scoresSection").style.display = "block";
}

// Enable/disable control buttons
function enableButtons(enabled) {
	document.getElementById("upBtn").disabled = !enabled;
	document.getElementById("downBtn").disabled = !enabled;
	document.getElementById("nextBtn").disabled = !enabled;
}

// Show/hide loading overlay
function showLoading(show) {
	const overlay = document.getElementById("loadingOverlay");
	if (show) {
		overlay.classList.remove("hidden");
	} else {
		overlay.classList.add("hidden");
	}
}

// Show error message
function showError(message) {
	alert("Error: " + message);
}

// Handle ticker change
async function handleTickerChange(event) {
	state.selectedTicker = event.target.value;
	console.log(`Ticker changed to: ${state.selectedTicker}`);
	showLoading(true);
	await handleReset(true); // Reset the demo for the new ticker
	showLoading(false);
}

// Handle model change
async function handleModelChange(event) {
	console.log(`Model changed to: ${event.target.value}`);
	showLoading(true);

	// Reload the model
	await loadModel();

	// Reset the demo
	await handleReset(true);

	showLoading(false);
}

// Setup event listeners
function setupEventListeners() {
	document.getElementById("upBtn").addEventListener("click", handleUpClick);
	document.getElementById("downBtn").addEventListener("click", handleDownClick);
	document.getElementById("nextBtn").addEventListener("click", handleNextDay);
	document
		.getElementById("resetBtn")
		.addEventListener("click", () => handleReset(false));
	document
		.getElementById("tickerSelect")
		.addEventListener("change", handleTickerChange);
	document
		.getElementById("modelSelect")
		.addEventListener("change", handleModelChange);
}

// Initialize on page load
document.addEventListener("DOMContentLoaded", init);

// Mobile navigation functionality
document.addEventListener("DOMContentLoaded", function () {
	const navToggle = document.querySelector(".nav-toggle");
	const navMenu = document.querySelector(".nav-menu");

	if (navToggle && navMenu) {
		navToggle.addEventListener("click", function () {
			navMenu.classList.toggle("active");
			navToggle.classList.toggle("active");
		});
	}
});
