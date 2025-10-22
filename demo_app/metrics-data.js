// Model Metrics Data
const metricsData = {
    models: {
        lstm: {
            name: 'LSTM',
            icon: '🧠',
            metrics: {
                mse: 0.142,
                mae: 0.087,
                r2Score: 0.891,
                directionAccuracy: 73.2,
                trainingTime: '45 min'
            },
            trends: {
                mse: { direction: 'down', value: 12 },
                mae: { direction: 'down', value: 5 },
                r2Score: { direction: 'up', value: 8 },
                directionAccuracy: { direction: 'up', value: 3 }
            },
            status: 'best'
        },
        xgb: {
            name: 'XGBoost',
            icon: '🌳',
            metrics: {
                mse: 0.156,
                mae: 0.092,
                r2Score: 0.874,
                directionAccuracy: 71.8,
                trainingTime: '12 min'
            },
            trends: {
                mse: { direction: 'down', value: 8 },
                mae: { direction: 'down', value: 3 },
                r2Score: { direction: 'up', value: 5 },
                directionAccuracy: { direction: 'up', value: 2 }
            },
            status: 'good'
        },
        ridge: {
            name: 'Ridge',
            icon: '📏',
            metrics: {
                mse: 0.198,
                mae: 0.121,
                r2Score: 0.823,
                directionAccuracy: 68.5,
                trainingTime: '2 min'
            },
            trends: {
                mse: { direction: 'down', value: 2 },
                mae: { direction: 'down', value: 1 },
                r2Score: { direction: 'up', value: 1 },
                directionAccuracy: { direction: 'up', value: 1 }
            },
            status: 'baseline'
        }
    },
    
    featureImportance: [
        { name: 'Previous Close Price', importance: 0.85 },
        { name: 'Trading Volume', importance: 0.72 },
        { name: 'News Sentiment Score', importance: 0.68 },
        { name: 'Moving Average (20d)', importance: 0.54 },
        { name: 'RSI', importance: 0.41 },
        { name: 'MACD', importance: 0.38 },
        { name: 'Bollinger Bands', importance: 0.35 },
        { name: 'Market Cap', importance: 0.29 }
    ],

    chartData: {
        trainingLoss: {
            epochs: Array.from({length: 50}, (_, i) => i + 1),
            training: Array.from({length: 50}, (_, i) => 0.5 * Math.exp(-i/20) + 0.1 + Math.random() * 0.05),
            validation: Array.from({length: 50}, (_, i) => 0.6 * Math.exp(-i/25) + 0.15 + Math.random() * 0.05)
        },
        scatterPlot: {
            actual: Array.from({length: 100}, () => Math.random() * 100 + 50),
            predicted: Array.from({length: 100}, (_, i) => (Math.random() * 100 + 50) * 0.9 + Math.random() * 10)
        }
    }
};

// Function to get metrics for a specific model
function getModelMetrics(modelType) {
    return metricsData.models[modelType] || metricsData.models.lstm;
}

// Function to get all models for comparison
function getAllModelsComparison() {
    return Object.entries(metricsData.models).map(([key, model]) => ({
        key,
        ...model
    }));
}

// Function to get feature importance data
function getFeatureImportance() {
    return metricsData.featureImportance;
}

// Function to get chart data
function getChartData() {
    return metricsData.chartData;
}
