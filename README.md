# Go Autograd

A simple and effective automatic differentiation (autograd) library for Go, inspired by PyTorch's autograd and Andrej Karpathy's micrograd. Perfect for building and training neural networks from scratch.

## Features

- **Automatic Differentiation**: Compute gradients automatically using reverse-mode autodiff
- **Computational Graph**: Dynamic computation graph construction
- **Rich Operations**: Support for arithmetic operations, power, exp, log, and more
- **Activation Functions**: Built-in ReLU, Sigmoid, and Tanh activations
- **Neural Network Building Blocks**: Neuron, Layer, and MLP (Multi-Layer Perceptron) components
- **Loss Functions**: MSE and Binary Cross-Entropy loss
- **Pure Go**: No external dependencies, uses only Go standard library
- **Well-Tested**: Comprehensive test suite with 20+ tests

## Requirements

- Go 1.21 or higher

## Installation

```bash
go get github.com/CosmoBean/go-auto-grad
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

## Examples

Run the included examples:

```bash
# Basic operations and gradients
go run examples/simple.go

# Train a neural network on XOR problem
go run examples/neural_net.go
```

## Testing

Run the test suite:

```bash
go test ./autograd -v
```

All tests should pass:
```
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
- Batch processing
- Serialization/deserialization of models
- More loss functions
- Visualization tools for computational graphs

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
