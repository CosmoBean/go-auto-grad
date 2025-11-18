# Go Autograd

A simple and effective automatic differentiation (autograd) library for Go, inspired by PyTorch's autograd and Andrej Karpathy's micrograd. Perfect for building and training neural networks from scratch.

## Features

- **Automatic Differentiation**: Compute gradients automatically using reverse-mode autodiff
- **Computational Graph**: Dynamic computation graph construction
- **Rich Operations**: Support for arithmetic operations, power, exp, log, and more
- **Activation Functions**: Built-in ReLU, Sigmoid, and Tanh activations
- **Neural Network Building Blocks**: Neuron, Layer, and MLP (Multi-Layer Perceptron) components
- **Loss Functions**: MSE and Binary Cross-Entropy loss
- **Database Integration**: Built-in support for SQLite and PostgreSQL to save/load models and track training metrics
- **Model Persistence**: Serialize and deserialize models with metadata and training history
- **CI/CD Ready**: GitHub Actions workflow for automated testing across multiple platforms
- **Well-Tested**: Comprehensive test suite with 20+ tests covering all functionality

## Requirements

- Go 1.21 or higher
- CGO enabled (required for SQLite support)
- GCC or compatible C compiler (for SQLite)
- Docker & Docker Compose (optional, for PostgreSQL integration tests)
- Make (optional, for convenient commands)

### Platform-Specific Requirements

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install -y gcc sqlite3 libsqlite3-dev
```

**macOS:**
```bash
brew install sqlite3
```

**Windows:**
```powershell
choco install sqlite gcc
# Or use MSYS2/MinGW-w64 for GCC
```

## Installation

```bash
# Enable CGO (required for SQLite)
export CGO_ENABLED=1

# Install the package
go get github.com/CosmoBean/go-auto-grad
```

## Quick Commands

This project includes a Makefile for convenient operations:

```bash
# Run tests
make test                  # Run unit tests (SQLite only)
make test-integration     # Run integration tests with PostgreSQL (requires Docker)
make test-all             # Run all tests
make test-coverage        # Generate coverage report

# Run examples
make run-simple           # Run simple autograd example
make run-neural           # Run neural network training
make run-database         # Run database integration example

# Docker operations
make docker-up            # Start PostgreSQL container
make docker-down          # Stop all containers
make docker-test          # Run tests in Docker
make docker-pgadmin       # Start PgAdmin web interface

# Development
make fmt                  # Format code
make vet                  # Run go vet
make lint                 # Run linter
make clean                # Clean build artifacts
```

## Quick Start

### Basic Operations

```go
package main

import (
    "fmt"
    "github.com/CosmoBean/go-auto-grad/autograd"
)

func main() {
    // Create values
    x := autograd.NewValue(2.0)
    y := autograd.NewValue(3.0)

    // Perform operations
    z := x.Mul(y).Add(x.Pow(2.0))

    // Compute gradients
    z.Backward()

    fmt.Printf("z = %.4f\n", z.Data)
    fmt.Printf("dz/dx = %.4f\n", x.Grad)
    fmt.Printf("dz/dy = %.4f\n", y.Grad)
}
```

### Training a Neural Network

```go
package main

import (
    "github.com/CosmoBean/go-auto-grad/autograd"
)

func main() {
    // Create a neural network: 2 inputs -> 4 hidden -> 1 output
    model := autograd.NewMLP(2, []int{4, 1})

    // Training data (XOR problem)
    inputs := [][]*autograd.Value{
        {autograd.NewValue(0.0), autograd.NewValue(0.0)},
        {autograd.NewValue(0.0), autograd.NewValue(1.0)},
        {autograd.NewValue(1.0), autograd.NewValue(0.0)},
        {autograd.NewValue(1.0), autograd.NewValue(1.0)},
    }

    targets := [][]*autograd.Value{
        {autograd.NewValue(0.0)},
        {autograd.NewValue(1.0)},
        {autograd.NewValue(1.0)},
        {autograd.NewValue(0.0)},
    }

    // Training loop
    learningRate := 0.1
    for epoch := 0; epoch < 100; epoch++ {
        // Forward pass
        totalLoss := autograd.NewValue(0.0)
        for i := range inputs {
            pred := model.Forward(inputs[i])
            loss := autograd.MSELoss(pred, targets[i])
            totalLoss = totalLoss.Add(loss)
        }

        // Backward pass
        model.ZeroGrad()
        totalLoss.Backward()

        // Update parameters
        for _, p := range model.Parameters() {
            p.Data -= learningRate * p.Grad
        }
    }
}
```

### Database Integration

Go Autograd includes built-in support for persisting models and tracking training metrics using SQLite or PostgreSQL.

```go
package main

import (
    "github.com/CosmoBean/go-auto-grad/autograd"
    "github.com/CosmoBean/go-auto-grad/storage"
    "time"
)

func main() {
    // Create SQLite storage
    store, _ := storage.NewSQLiteStorage("models.db")
    defer store.Close()
    store.Initialize()

    // Create and train model
    model := autograd.NewMLP(2, []int{8, 1})

    // Create metadata
    metadata := &storage.ModelMetadata{
        ID:          "my-model-v1",
        Name:        "XOR Classifier",
        Description: "Neural network for XOR problem",
        Architecture: "MLP(2 -> 8 -> 1)",
        Tags: map[string]string{
            "task": "classification",
            "version": "1.0",
        },
    }

    // During training, save metrics
    for epoch := 0; epoch < 100; epoch++ {
        // ... training code ...

        metric := &storage.TrainingMetric{
            ModelID:   "my-model-v1",
            Epoch:     epoch,
            Loss:      loss.Data,
            Accuracy:  accuracy,
            Timestamp: time.Now(),
        }
        store.SaveMetric(metric)
    }

    // Save the trained model
    snapshot := storage.SerializeModel(model, metadata)
    store.SaveModel(snapshot)

    // Later: Load the model
    loadedSnapshot, _ := store.LoadModel("my-model-v1")
    loadedModel := storage.DeserializeModel(loadedSnapshot)

    // Retrieve training history
    metrics, _ := store.GetMetrics("my-model-v1")
    for _, m := range metrics {
        fmt.Printf("Epoch %d: Loss=%.4f, Accuracy=%.2f%%\n",
            m.Epoch, m.Loss, m.Accuracy*100)
    }
}
```

**PostgreSQL Support:**
```go
// Use PostgreSQL instead of SQLite
store, _ := storage.NewPostgresStorage(
    "host=localhost port=5432 user=postgres password=secret dbname=autograd sslmode=disable",
)
```

## API Reference

### Value

The core type that represents a scalar value in the computational graph.

**Creation:**
```go
v := autograd.NewValue(5.0)
v.SetLabel("x")  // Optional label for debugging
```

**Arithmetic Operations:**
- `Add(other *Value) *Value` - Addition
- `Sub(other *Value) *Value` - Subtraction
- `Mul(other *Value) *Value` - Multiplication
- `Div(other *Value) *Value` - Division
- `Pow(n float64) *Value` - Power
- `Neg() *Value` - Negation

**Mathematical Functions:**
- `Exp() *Value` - Exponential (e^x)
- `Log() *Value` - Natural logarithm

**Activation Functions:**
- `ReLU() *Value` - Rectified Linear Unit: max(0, x)
- `Sigmoid() *Value` - Sigmoid: 1 / (1 + e^(-x))
- `Tanh() *Value` - Hyperbolic tangent

**Gradient Operations:**
- `Backward()` - Compute gradients via backpropagation
- `ZeroGrad()` - Reset all gradients to zero

### Neural Network Components

**Neuron:**
```go
neuron := autograd.NewNeuron(inputSize, useNonlinearity)
output := neuron.Forward(inputs)
params := neuron.Parameters()
```

**Layer:**
```go
layer := autograd.NewLayer(inputSize, outputSize, useNonlinearity)
outputs := layer.Forward(inputs)
params := layer.Parameters()
```

**MLP (Multi-Layer Perceptron):**
```go
// Example: 3 inputs -> 4 hidden -> 4 hidden -> 1 output
mlp := autograd.NewMLP(3, []int{4, 4, 1})
outputs := mlp.Forward(inputs)
params := mlp.Parameters()
```

### Loss Functions

**Mean Squared Error:**
```go
loss := autograd.MSELoss(predictions, targets)
```

**Binary Cross-Entropy:**
```go
loss := autograd.BinaryCrossEntropyLoss(predictions, targets)
```

### Storage API

**Create Storage:**
```go
// SQLite
store, err := storage.NewSQLiteStorage("models.db")

// PostgreSQL
store, err := storage.NewPostgresStorage("postgresql://user:pass@host/db")
```

**Initialize Database:**
```go
err := store.Initialize() // Creates tables if they don't exist
```

**Save Model:**
```go
snapshot := storage.SerializeModel(mlp, metadata)
err := store.SaveModel(snapshot)
```

**Load Model:**
```go
snapshot, err := store.LoadModel("model-id")
mlp := storage.DeserializeModel(snapshot)
```

**List Models:**
```go
models, err := store.ListModels()
for _, m := range models {
    fmt.Printf("%s: %s\n", m.ID, m.Name)
}
```

**Save Training Metrics:**
```go
metric := &storage.TrainingMetric{
    ModelID:  "model-id",
    Epoch:    epoch,
    Loss:     loss.Data,
    Accuracy: accuracy,
}
err := store.SaveMetric(metric)
```

**Get Training History:**
```go
metrics, err := store.GetMetrics("model-id")
```

**Delete Model:**
```go
err := store.DeleteModel("model-id") // Also deletes associated metrics
```

## Examples

Run the included examples:

```bash
# Basic operations and gradients
go run examples/simple.go

# Train a neural network on XOR problem
go run examples/neural_net.go

# Train with database integration (model persistence + metrics tracking)
go run examples/with_database.go
```

## Testing

### Unit Tests (SQLite Only)

Run unit tests without external dependencies:

```bash
# Using Make
make test

# Or directly with Go
go test ./autograd ./storage -v

# With coverage
make test-coverage
# Or: go test ./autograd ./storage -coverprofile=coverage.out
# Then: go tool cover -html=coverage.out
```

### Integration Tests (PostgreSQL)

Test with PostgreSQL database using Docker:

```bash
# Start PostgreSQL container
make docker-up
# Or: docker-compose up -d postgres

# Wait a few seconds for PostgreSQL to be ready, then run integration tests
make test-integration

# Or run PostgreSQL tests directly
POSTGRES_HOST=localhost \
POSTGRES_PORT=5432 \
POSTGRES_USER=autograd \
POSTGRES_PASSWORD=autograd_secret \
POSTGRES_DB=autograd_test \
POSTGRES_SSLMODE=disable \
go test ./storage -v -run TestPostgres

# Clean up
make docker-down
# Or: docker-compose down
```

### All Tests

Run all tests including integration tests:

```bash
make test-all
```

### Test in Docker

Run tests in a Docker container (includes PostgreSQL):

```bash
make docker-test
# Or: docker-compose run --rm test
```

### Test Results

All tests should pass:
```
Autograd Tests (20+ tests):
PASS: TestBasicAddition
PASS: TestBasicMultiplication
PASS: TestSubtraction
PASS: TestDivision
PASS: TestPower
PASS: TestExp
PASS: TestLog
PASS: TestTanh
PASS: TestSigmoid
PASS: TestReLU
PASS: TestChainRule
PASS: TestComplexExpression
... and more

Storage Tests (SQLite):
PASS: TestSQLiteStorage
PASS: TestModelSerialization
PASS: TestSaveAndLoadModel
PASS: TestSaveAndRetrieveMetrics
... and more

Storage Tests (PostgreSQL - integration):
PASS: TestPostgresStorage
PASS: TestPostgresJSONBFeatures
```

## CI/CD

This project includes a comprehensive GitHub Actions workflow that:

- Tests on multiple Go versions (1.21, 1.22, 1.23)
- Tests on multiple platforms (Ubuntu, macOS, Windows)
- Runs all unit tests with race detection
- Runs all examples to ensure they work
- Checks code formatting with `gofmt`
- Runs `go vet` for static analysis
- Optional linting with `golangci-lint`
- Generates code coverage reports

The CI pipeline runs automatically on pushes and pull requests.

## Docker Support

### Docker Compose

The project includes Docker Compose configuration for easy database setup:

**Services:**
- `postgres` - PostgreSQL 16 database for model storage
- `pgadmin` - Web-based database management tool (optional)
- `test` - Test runner service

**Basic Usage:**

```bash
# Start PostgreSQL
docker-compose up -d postgres

# Check service health
docker-compose ps

# View logs
docker-compose logs postgres

# Stop services
docker-compose down

# Remove all data
docker-compose down -v
```

**Run Tests with Docker:**

```bash
# Run tests in container
docker-compose run --rm test

# Or use Make
make docker-test
```

**Start PgAdmin (Database Management):**

```bash
# Start PgAdmin
make docker-pgadmin
# Or: docker-compose --profile tools up -d pgadmin

# Access at http://localhost:5050
# Email: admin@autograd.com
# Password: admin

# Add PostgreSQL server in PgAdmin:
# Host: postgres
# Port: 5432
# Database: autograd_test
# Username: autograd
# Password: autograd_secret
```

### Dockerfile

Build and run the application in Docker:

```bash
# Build image
docker build -t go-autograd:latest .

# Run examples
docker run --rm go-autograd:latest ./simple
docker run --rm go-autograd:latest ./neural_net

# Run tests
docker build --target test -t go-autograd:test .
docker run --rm go-autograd:test
```

### Environment Variables

PostgreSQL connection can be configured via environment variables:

```bash
POSTGRES_HOST=localhost      # Default: localhost
POSTGRES_PORT=5432          # Default: 5432
POSTGRES_USER=autograd      # Default: autograd
POSTGRES_PASSWORD=secret    # Default: autograd_secret
POSTGRES_DB=autograd_test   # Default: autograd_test
POSTGRES_SSLMODE=disable    # Default: disable
```

## How It Works

Go Autograd uses **reverse-mode automatic differentiation** (backpropagation):

1. **Forward Pass**: Operations build a dynamic computational graph, storing references to parent nodes
2. **Backward Pass**: Starting from the output, gradients are computed recursively using the chain rule
3. **Topological Sort**: Ensures gradients are computed in the correct order

### Example: Computing Gradients

For the expression `z = x * y + x^2`:

```go
x := autograd.NewValue(2.0)
y := autograd.NewValue(3.0)

z := x.Mul(y).Add(x.Pow(2.0))  // z = x*y + x^2 = 2*3 + 2^2 = 10
z.Backward()

// Gradients:
// dz/dx = y + 2*x = 3 + 2*2 = 7
// dz/dy = x = 2
fmt.Printf("dz/dx = %.4f\n", x.Grad)  // 7.0000
fmt.Printf("dz/dy = %.4f\n", y.Grad)  // 2.0000
```

## Design Principles

As an expert data scientist, this implementation follows these principles:

1. **Simplicity**: Clean, readable code that's easy to understand and modify
2. **Correctness**: Comprehensive test suite ensuring mathematical accuracy
3. **Efficiency**: Minimal memory allocations, efficient gradient computation
4. **Composability**: Operations compose naturally to build complex expressions
5. **Practical**: Includes real components needed for building neural networks

## Performance Considerations

- Each operation creates a new Value node in the computational graph
- Memory usage grows with expression complexity
- For production deep learning, consider specialized frameworks (PyTorch, TensorFlow)
- This library is ideal for:
  - Learning and understanding autograd
  - Small to medium neural networks
  - Research and prototyping
  - Educational purposes

## Limitations

- Only supports scalar values (no tensors/matrices)
- CPU-only (no GPU acceleration)
- No built-in optimizers (SGD implementation is manual)
- Limited activation functions compared to full frameworks

## Future Enhancements

Potential areas for expansion:
- Tensor support (multi-dimensional arrays)
- More activation functions (Softmax, LeakyReLU, etc.)
- Built-in optimizers (Adam, RMSprop, etc.)
- Batch processing and data loaders
- More loss functions (Softmax Cross-Entropy, Huber, etc.)
- Visualization tools for computational graphs
- Model checkpointing and early stopping
- Distributed training support
- Additional database backends (MongoDB, Redis)

## Troubleshooting

### CGO Errors

**Error: `CGO_ENABLED=0 not supported`**
```bash
# Solution: Enable CGO
export CGO_ENABLED=1
```

**Error: `gcc: command not found`**
```bash
# Linux
sudo apt-get install gcc

# macOS
xcode-select --install

# Windows
# Install MinGW-w64 or MSYS2
```

**Error: `sqlite3.h: No such file or directory`**
```bash
# Linux
sudo apt-get install libsqlite3-dev

# macOS
brew install sqlite3

# Windows
choco install sqlite
```

**Windows: CGO compilation issues**
- Use MSYS2 or MinGW-w64 for GCC
- Ensure GCC is in your PATH
- Run commands from Git Bash or MSYS2 shell

### Test Failures

**PostgreSQL tests failing:**
- Tests automatically skip if PostgreSQL is not available
- To run PostgreSQL tests: `make docker-up && make test-integration`

**Race detector warnings:**
- Use `-race` flag to detect race conditions
- These are warnings, not necessarily errors

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

See LICENSE file for details.

## Acknowledgments

Inspired by:
- [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy
- PyTorch's autograd system
- The neural networks from scratch community

## References

- [Automatic Differentiation](https://en.wikipedia.org/wiki/Automatic_differentiation)
- [Backpropagation](https://en.wikipedia.org/wiki/Backpropagation)
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)

---

Built with ❤️ in Go
