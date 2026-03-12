import jax
import jax.numpy as jnp
from logistic_regression import JaxLogisticRegression, generate_data

def test_initialization():
    model = JaxLogisticRegression(learning_rate=0.1, epochs=50, random_seed=123)
    assert model.learning_rate == 0.1
    assert model.epochs == 50
    assert model.W is None
    assert model.b is None

def test_fit_and_predict_shapes():
    rng = jax.random.PRNGKey(0)
    X, y = generate_data(rng, 100)
    
    model = JaxLogisticRegression(epochs=5)
    model.fit(X, y, verbose=False)
    
    assert model.W.shape == (2,)
    assert model.b.shape == ()
    
    preds = model.predict(X)
    assert preds.shape == (100,)
    
    probs = model.predict_proba(X)
    assert probs.shape == (100,)
    assert jnp.all((probs >= 0) & (probs <= 1))

def test_convergence():
    rng = jax.random.PRNGKey(1)
    # Linearly separable data
    X_train, y_train = generate_data(rng, 500)
    
    model = JaxLogisticRegression(learning_rate=0.5, epochs=200)
    model.fit(X_train, y_train, verbose=False)
    
    acc = model.score(X_train, y_train)
    # Should easily get > 95% on simple linearly separable data
    assert acc > 0.95

def test_unfitted_error():
    model = JaxLogisticRegression()
    rng = jax.random.PRNGKey(2)
    X, _ = generate_data(rng, 10)
    
    try:
        model.predict(X)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not fitted yet" in str(e)

def test_save_load(tmp_path):
    import os
    rng = jax.random.PRNGKey(3)
    X, y = generate_data(rng, 100)
    
    # Train a model
    model = JaxLogisticRegression(learning_rate=0.2, epochs=10)
    model.fit(X, y, verbose=False)
    
    # Save the model
    filepath = os.path.join(tmp_path, "test_model.npz")
    model.save(filepath)
    
    # Create a new model and load
    loaded_model = JaxLogisticRegression()
    loaded_model.load(filepath)
    
    # Check if loaded parameters match
    assert jnp.allclose(model.W, loaded_model.W)
    assert jnp.allclose(model.b, loaded_model.b)
    assert model.learning_rate == loaded_model.learning_rate
    assert model.epochs == loaded_model.epochs
    
    # Cleanup
    if os.path.exists(filepath):
        os.remove(filepath)

# --- Property-Based Testing Tutorial ---
# We use the 'hypothesis' library to generate arbitrary inputs.
# This test is computationally lightweight because we do not train the model;
# we only run the forward pass (`predict_proba`) and verify the output bounds.
try:
    from hypothesis import given, settings, strategies as st
    import hypothesis.extra.numpy as hnp
    
    @given(
        # Generate arbitrary input features X (e.g. 1 to 50 samples, 2 features)
        X=hnp.arrays(dtype=jnp.float32, shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=50)),
        # Generate arbitrary Weights W
        W=hnp.arrays(dtype=jnp.float32, shape=(2,)),
        # Generate an arbitrary Bias b
        b=st.floats(allow_nan=False, allow_infinity=False)
    )
    @settings(max_examples=50) # Run 'predict_proba' 50 times with different random inputs
    def test_predict_proba_range_property(X, W, b):
        model = JaxLogisticRegression()
        model.W = jnp.array(W)
        model.b = jnp.array(b)
        
        # If X shape doesn't align with W (e.g., number of features), skip this generated example
        if X.shape[1] != model.W.shape[0]:
            return
            
        probs = model.predict_proba(jnp.array(X))
        
        # Core Property: Probabilities MUST strictly be between 0.0 and 1.0
        assert jnp.all(probs >= 0.0)
        assert jnp.all(probs <= 1.0)
        # They should also not be NaN or Inf (unless inputs overflowed excessively before sigmoid)
        assert not jnp.any(jnp.isnan(probs))

    @given(
        # Generate arbitrary input features X
        X=hnp.arrays(dtype=jnp.float32, shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=50)),
        # Generate arbitrary Weights W
        W=hnp.arrays(dtype=jnp.float32, shape=(2,)),
        # Generate an arbitrary Bias b
        b=st.floats(allow_nan=False, allow_infinity=False),
        # Generate an arbitrary threshold between 0.0 and 1.0
        threshold=st.floats(min_value=0.0, max_value=1.0)
    )
    @settings(max_examples=50)
    def test_prediction_threshold_consistency(X, W, b, threshold):
        model = JaxLogisticRegression()
        model.W = jnp.array(W)
        model.b = jnp.array(b)
        
        if X.shape[1] != model.W.shape[0]:
            return
            
        X_arr = jnp.array(X)
        
        # Calculate raw probabilities
        probs = model.predict_proba(X_arr)
        
        # Calculate binary predictions using the provided threshold
        preds = model.predict(X_arr, threshold=threshold)
        
        # Manually calculate the expected binary predictions
        expected_preds = (probs >= threshold).astype(jnp.int32)
        
        # Core Property: The predict function must logically match the manual thresholding
        assert jnp.all(preds == expected_preds)

except ImportError:
    pass # hypothesis not installed, skipping the tutorial test

if __name__ == "__main__":
    import tempfile
    
    print("Running tests...")
    test_initialization()
    test_fit_and_predict_shapes()
    test_convergence()
    test_unfitted_error()
    
    with tempfile.TemporaryDirectory() as tmp_path:
        test_save_load(tmp_path)
        
    print("All tests passed successfully!")
