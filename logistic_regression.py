import jax
import jax.numpy as jnp
from functools import partial

class JaxLogisticRegression:
    def __init__(self, learning_rate=0.5, epochs=100, random_seed=42):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.rng = jax.random.PRNGKey(random_seed)
        self.W = None
        self.b = None
        
    def _init_params(self, num_features):
        self.rng, w_key, b_key = jax.random.split(self.rng, 3)
        self.W = jax.random.normal(w_key, (num_features,))
        self.b = jax.random.normal(b_key, ())
        
    @staticmethod
    @jax.jit
    def _predict_proba(W, b, X):
        logits = jnp.dot(X, W) + b
        return jax.nn.sigmoid(logits)
        
    @staticmethod
    @jax.jit
    def _loss_fn(W, b, X, y):
        preds = JaxLogisticRegression._predict_proba(W, b, X)
        # Add epsilon to prevent log(0) and log(1)
        eps = 1e-7
        preds = jnp.clip(preds, eps, 1.0 - eps)
        loss = -jnp.mean(y * jnp.log(preds) + (1 - y) * jnp.log(1 - preds))
        return loss
        
    @staticmethod
    @partial(jax.jit, static_argnums=(4,))
    def _update(W, b, X, y, learning_rate):
        grads_W, grads_b = jax.grad(JaxLogisticRegression._loss_fn, argnums=(0, 1))(W, b, X, y)
        W = W - learning_rate * grads_W
        b = b - learning_rate * grads_b
        return W, b
        
    def fit(self, X, y, verbose=True):
        if self.W is None or self.b is None:
            self._init_params(X.shape[1])
            
        for epoch in range(1, self.epochs + 1):
            self.W, self.b = self._update(self.W, self.b, X, y, self.learning_rate)
            
            if verbose and epoch % (self.epochs // 10 if self.epochs >= 10 else 1) == 0:
                train_loss = self._loss_fn(self.W, self.b, X, y)
                print(f"Epoch {epoch:03d}/{self.epochs} | Loss: {train_loss:.4f}")
                
        return self

    def predict_proba(self, X):
        if self.W is None or self.b is None:
            raise ValueError("Model is not fitted yet. Call 'fit' first.")
        return self._predict_proba(self.W, self.b, X)
        
    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(jnp.int32)
        
    def score(self, X, y):
        preds = self.predict(X)
        return jnp.mean(preds == y)

    def save(self, filepath):
        import numpy as np
        if self.W is None or self.b is None:
            raise ValueError("Model has not been fitted yet.")
        np.savez(filepath, W=np.array(self.W), b=np.array(self.b),
                 learning_rate=self.learning_rate, epochs=self.epochs)

    def load(self, filepath):
        import numpy as np
        data = np.load(filepath)
        self.W = jnp.array(data['W'])
        self.b = jnp.array(data['b'])
        self.learning_rate = float(data['learning_rate'])
        self.epochs = int(data['epochs'])
        return self

    def plot_decision_boundary(self, X, y, title="Decision Boundary"):
        import numpy as np
        import matplotlib.pyplot as plt
        
        # Determine grid ranges
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        
        # Generate grid
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                             np.arange(y_min, y_max, 0.05))
        
        # Predict on grid points
        grid_points = jnp.c_[xx.ravel(), yy.ravel()]
        Z = self.predict(grid_points)
        Z = Z.reshape(xx.shape)
        
        # Plot
        plt.figure(figsize=(8, 6))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
        plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.coolwarm)
        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.show()

# Helper for testing
def generate_data(rng, num_samples):
    x_key, y_key = jax.random.split(rng)
    X = jax.random.normal(x_key, (num_samples, 2))
    # True if sum of features > 0, basically linearly separable
    y = (X[:, 0] + X[:, 1] > 0).astype(jnp.float32)
    return X, y

if __name__ == "__main__":
    print("--- Testing JaxLogisticRegression Class ---")
    rng = jax.random.PRNGKey(42)
    rng, train_key, test_key = jax.random.split(rng, 3)
    
    X_train, y_train = generate_data(train_key, 1000)
    X_test, y_test = generate_data(test_key, 200)
    
    model = JaxLogisticRegression(learning_rate=0.5, epochs=100)
    
    print("Training...")
    model.fit(X_train, y_train)
    
    acc = model.score(X_test, y_test)
    print(f"\nFinal Test Accuracy: {acc * 100:.2f}%")
    print(f"Learned Weights: {model.W}")
    print(f"Learned Bias: {model.b}")
