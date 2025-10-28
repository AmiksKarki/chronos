#!/usr/bin/env python3
"""
Quick test script for Chronos model
Tests loading and basic inference on a small sample
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_chronos_import():
    """Test if chronos library is installed"""
    print("=" * 60)
    print("TEST 1: Checking Chronos library installation")
    print("=" * 60)
    try:
        from chronos import ChronosPipeline
        print("✅ Chronos library is installed")
        return True
    except ImportError as e:
        print("❌ Chronos library not found")
        print("\nInstall with:")
        print("  pip install git+https://github.com/amazon-science/chronos-forecasting.git")
        return False

def test_model_files():
    """Check if all required model files exist"""
    print("\n" + "=" * 60)
    print("TEST 2: Checking model files")
    print("=" * 60)
    
    model_dir = Path("models/saved/chronos")
    required_files = [
        "config.json",
        "generation_config.json", 
        "model.safetensors",
        "training_info.json"
    ]
    
    all_exist = True
    for file in required_files:
        file_path = model_dir / file
        if file_path.exists():
            size = file_path.stat().st_size / (1024 * 1024)  # MB
            print(f"✅ {file:30} ({size:.2f} MB)")
        else:
            print(f"❌ {file:30} NOT FOUND")
            all_exist = False
    
    return all_exist

def test_model_loading():
    """Test loading the model"""
    print("\n" + "=" * 60)
    print("TEST 3: Loading fine-tuned Chronos model")
    print("=" * 60)
    
    try:
        from chronos import ChronosPipeline
        import torch
        
        model_path = "models/saved/chronos"
        print(f"Loading from: {model_path}")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        pipeline = ChronosPipeline.from_pretrained(
            model_path,
            device_map=device,
            dtype=torch.float32,  # Use float32 for CPU
        )
        
        print("✅ Model loaded successfully!")
        print(f"   Model type: {type(pipeline.model).__name__}")
        print(f"   Device: {pipeline.model.device}")
        
        return True, pipeline
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False, None

def test_inference(pipeline):
    """Test basic inference"""
    print("\n" + "=" * 60)
    print("TEST 4: Running inference on dummy data")
    print("=" * 60)
    
    try:
        import torch
        import numpy as np
        
        # Create dummy price data (100 days of stock prices around $150)
        np.random.seed(42)
        context = np.cumsum(np.random.randn(100) * 2) + 150
        context_tensor = torch.tensor(context, dtype=torch.float32)
        
        print(f"Context shape: {context_tensor.shape}")
        print(f"Context (last 5 values): {context[-5:]}")
        
        # Generate forecast
        prediction_length = 5
        num_samples = 10
        
        print(f"\nGenerating forecast...")
        print(f"  Prediction length: {prediction_length}")
        print(f"  Num samples: {num_samples}")
        
        with torch.no_grad():
            forecast = pipeline.predict(
                inputs=context_tensor,
                prediction_length=prediction_length,
                num_samples=num_samples,
            )
        
        # Extract forecast
        forecast_array = forecast[0].cpu().numpy()  # Shape: [num_samples, prediction_length]
        
        print(f"\n✅ Forecast generated!")
        print(f"   Forecast shape: {forecast_array.shape}")
        print(f"   Median forecast (next 5 days): {np.median(forecast_array, axis=0)}")
        print(f"   10th percentile: {np.percentile(forecast_array, 10, axis=0)}")
        print(f"   90th percentile: {np.percentile(forecast_array, 90, axis=0)}")
        
        return True
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_predictor_class():
    """Test the ChronosPredictor wrapper class"""
    print("\n" + "=" * 60)
    print("TEST 5: Testing ChronosPredictor class")
    print("=" * 60)
    
    try:
        from models.chronos_model import ChronosPredictor
        import pandas as pd
        import numpy as np
        
        # Initialize predictor
        predictor = ChronosPredictor(
            context_length=100,
            prediction_length=5,
            num_samples=10,
            device="cpu"
        )
        
        print("✅ ChronosPredictor initialized")
        
        # Load model
        predictor.load()
        print("✅ Model loaded via ChronosPredictor")
        
        # Create dummy test data
        dates = pd.date_range('2020-01-01', periods=50, freq='D')
        test_df = pd.DataFrame({
            'ticker': ['AAPL'] * 50,
            'date': dates,
            'close': np.cumsum(np.random.randn(50) * 2) + 150,
        })
        
        print(f"\nTest DataFrame shape: {test_df.shape}")
        
        # Run evaluation
        print("\nRunning evaluation...")
        results = predictor.evaluate(test_df.iloc[:30])  # Use first 30 rows for quick test
        
        print(f"✅ Evaluation complete!")
        print(f"   Results shape: {results.shape}")
        print(f"\nSample results:")
        print(results.head())
        
        return True
    except Exception as e:
        print(f"❌ ChronosPredictor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("\n" + "🚀 " * 20)
    print("CHRONOS MODEL VERIFICATION")
    print("🚀 " * 20)
    
    # Test 1: Check library
    if not test_chronos_import():
        print("\n⚠️  Install chronos library and re-run tests")
        return False
    
    # Test 2: Check files
    if not test_model_files():
        print("\n⚠️  Model files missing! Check models/saved/chronos/")
        return False
    
    # Test 3: Load model
    success, pipeline = test_model_loading()
    if not success:
        return False
    
    # Test 4: Run inference
    if not test_inference(pipeline):
        return False
    
    # Test 5: Test wrapper class
    if not test_predictor_class():
        return False
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)
    print("\nYour Chronos model is ready to use!")
    print("\nNext steps:")
    print("  1. Integrate into demo_app/server.py")
    print("  2. Add to scripts/train.py and eval_model.py")
    print("  3. Compare performance against LSTM/XGBoost")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
