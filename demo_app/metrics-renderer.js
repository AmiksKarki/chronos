// Metrics Renderer - Dynamic metrics rendering functionality
class MetricsRenderer {
    constructor() {
        this.currentModel = 'lstm';
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.renderInitialContent();
    }

    setupEventListeners() {
        document.addEventListener('DOMContentLoaded', () => {
            // Mobile navigation toggle
            const navToggle = document.querySelector('.nav-toggle');
            const navMenu = document.querySelector('.nav-menu');

            if (navToggle) {
                navToggle.addEventListener('click', () => {
                    navMenu.classList.toggle('active');
                    navToggle.classList.toggle('active');
                });
            }

            // Model card selection
            const modelCards = document.querySelectorAll('.model-card');
            modelCards.forEach(card => {
                card.addEventListener('click', () => {
                    modelCards.forEach(c => c.classList.remove('active'));
                    card.classList.add('active');
                    this.currentModel = card.dataset.model;
                    this.updateMetricsForModel(this.currentModel);
                });
            });

            // Initialize with default model
            this.updateMetricsForModel(this.currentModel);
        });
    }

    renderInitialContent() {
        this.renderModelCards();
        this.renderQuickStats();
        this.renderComparisonTable();
        this.initializeCharts();
    }

    renderModelCards() {
        const modelCardsContainer = document.querySelector('.model-cards');
        if (!modelCardsContainer) return;

        const models = getAllModelsComparison();
        modelCardsContainer.innerHTML = models.map((model, index) => `
            <div class="model-card ${index === 0 ? 'active' : ''}" data-model="${model.key}">
                <div class="model-icon">${model.icon}</div>
                <div class="model-name">${model.name}</div>
                <div class="model-status">${index === 0 ? 'Active' : 'Available'}</div>
            </div>
        `).join('');
    }

    renderQuickStats() {
        const quickStats = document.querySelector('.stat-grid');
        if (!quickStats) return;

        const model = getModelMetrics(this.currentModel);
        quickStats.innerHTML = `
            <div class="stat-item">
                <div class="stat-value">${(model.metrics.directionAccuracy).toFixed(1)}%</div>
                <div class="stat-label">Accuracy</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${model.metrics.mse.toFixed(3)}</div>
                <div class="stat-label">MSE</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${model.metrics.r2Score.toFixed(3)}</div>
                <div class="stat-label">R² Score</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${model.metrics.directionAccuracy.toFixed(1)}%</div>
                <div class="stat-label">Direction Accuracy</div>
            </div>
        `;
    }

    updateMetricsForModel(modelType) {
        const model = getModelMetrics(modelType);
        
        // Update performance metrics cards
        this.updateMetricCards(model);
        this.renderQuickStats();
    }

    updateMetricCards(model) {
        console.log('Updating metric cards for model:', model);
        // Update MSE card
        const mseCard = document.querySelector('.metric-card:nth-child(1)');
        if (mseCard) {
            mseCard.querySelector('.metric-value').textContent = model.metrics.mse.toFixed(3);
            this.updateTrendIndicator(mseCard, model.trends.mse);
        }

        // Update R² Score card
        const r2Card = document.querySelector('.metric-card:nth-child(2)');
        if (r2Card) {
            r2Card.querySelector('.metric-value').textContent = model.metrics.r2Score.toFixed(3);
            this.updateTrendIndicator(r2Card, model.trends.r2Score);
        }

        // Update MAE card
        const maeCard = document.querySelector('.metric-card:nth-child(3)');
        if (maeCard) {
            maeCard.querySelector('.metric-value').textContent = model.metrics.mae.toFixed(3);
            this.updateTrendIndicator(maeCard, model.trends.mae);
        }

        // Update Direction Accuracy card
        const dirCard = document.querySelector('.metric-card:nth-child(4)');
        if (dirCard) {
            dirCard.querySelector('.metric-value').textContent = model.metrics.directionAccuracy.toFixed(1) + '%';
            this.updateTrendIndicator(dirCard, model.trends.directionAccuracy);
        }
    }

    updateTrendIndicator(card, trend) {
        const trendElement = card.querySelector('.metric-trend');
        if (trendElement) {
            trendElement.className = `metric-trend ${trend.direction === 'up' ? 'positive' : 'positive'}`;
            trendElement.textContent = `${trend.direction === 'up' ? '↑' : '↓'} ${trend.value}%`;
        }
    }

    renderComparisonTable() {
        const tableBody = document.querySelector('.comparison-table tbody');
        if (!tableBody) return;

        const models = getAllModelsComparison();
        tableBody.innerHTML = models.map((model, index) => `
            <tr class="${index === 0 ? 'best-model' : ''}">
                <td><span class="model-icon">${model.icon}</span> ${model.name}</td>
                <td>${model.metrics.mse.toFixed(3)}</td>
                <td>${model.metrics.mae.toFixed(3)}</td>
                <td>${model.metrics.r2Score.toFixed(3)}</td>
                <td>${model.metrics.directionAccuracy.toFixed(1)}%</td>
                <td>${model.metrics.trainingTime}</td>
                <td><span class="status-badge ${model.status}">${model.status.charAt(0).toUpperCase() + model.status.slice(1)}</span></td>
            </tr>
        `).join('');
    }

    renderFeatureImportance() {
        const featureContainer = document.querySelector('.feature-importance');
        if (!featureContainer) return;

        const features = getFeatureImportance();
        featureContainer.innerHTML = features.map(feature => `
            <div class="feature-item">
                <div class="feature-name">${feature.name}</div>
                <div class="feature-bar">
                    <div class="feature-fill" style="width: ${feature.importance * 100}%"></div>
                </div>
                <div class="feature-value">${feature.importance.toFixed(2)}</div>
            </div>
        `).join('');
    }

    initializeCharts() {
        const chartData = getChartData();
        
        // Training vs Validation Loss Chart
        const lossData = [
            {
                x: chartData.trainingLoss.epochs,
                y: chartData.trainingLoss.training,
                name: 'Training Loss',
                type: 'scatter',
                mode: 'lines',
                line: {color: '#1f77b4'}
            },
            {
                x: chartData.trainingLoss.epochs,
                y: chartData.trainingLoss.validation,
                name: 'Validation Loss',
                type: 'scatter',
                mode: 'lines',
                line: {color: '#ff7f0e'}
            }
        ];

        const lossLayout = {
            title: '',
            template: 'plotly_dark',
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            xaxis: {title: 'Epoch', gridcolor: 'rgba(255,255,255,0.1)', color: '#ffffff'},
            yaxis: {title: 'Loss', gridcolor: 'rgba(255,255,255,0.1)', color: '#ffffff'},
            legend: {font: {color: '#ffffff'}},
            margin: {t: 20, b: 40, l: 50, r: 20},
            font: {color: '#ffffff'}
        };

        if (document.getElementById('lossChart')) {
            Plotly.newPlot('lossChart', lossData, lossLayout, {responsive: true, displayModeBar: false});
        }

        // Scatter Plot
        const scatterData = [{
            x: chartData.scatterPlot.actual,
            y: chartData.scatterPlot.predicted,
            mode: 'markers',
            type: 'scatter',
            name: 'Predictions vs Actual',
            marker: {
                color: '#2ca02c',
                size: 8,
                opacity: 0.7
            }
        }];

        const scatterLayout = {
            title: '',
            template: 'plotly_dark',
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            xaxis: {title: 'Actual Values', gridcolor: 'rgba(255,255,255,0.1)', color: '#ffffff'},
            yaxis: {title: 'Predicted Values', gridcolor: 'rgba(255,255,255,0.1)', color: '#ffffff'},
            shapes: [{
                type: 'line',
                x0: 0, x1: 150,
                y0: 0, y1: 150,
                line: {color: '#d62728', width: 2, dash: 'dash'}
            }],
            margin: {t: 20, b: 40, l: 50, r: 20},
            font: {color: '#ffffff'}
        };

        if (document.getElementById('scatterChart')) {
            Plotly.newPlot('scatterChart', scatterData, scatterLayout, {responsive: true, displayModeBar: false});
        }
    }
}

// Initialize the metrics renderer
const metricsRenderer = new MetricsRenderer();
