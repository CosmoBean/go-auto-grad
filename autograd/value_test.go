package autograd

import (
	"math"
	"testing"
)

const epsilon = 1e-4

// assertClose checks if two floats are approximately equal
func assertClose(t *testing.T, got, want float64, msg string) {
	if math.Abs(got-want) > epsilon {
		t.Errorf("%s: got %.6f, want %.6f", msg, got, want)
	}
}

func TestBasicAddition(t *testing.T) {
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := a.Add(b)

	c.Backward()

	assertClose(t, c.Data, 5.0, "Addition result")
	assertClose(t, a.Grad, 1.0, "Gradient of a")
	assertClose(t, b.Grad, 1.0, "Gradient of b")
}

func TestBasicMultiplication(t *testing.T) {
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := a.Mul(b)

	c.Backward()

	assertClose(t, c.Data, 6.0, "Multiplication result")
	assertClose(t, a.Grad, 3.0, "Gradient of a")
	assertClose(t, b.Grad, 2.0, "Gradient of b")
}

func TestSubtraction(t *testing.T) {
	a := NewValue(5.0)
	b := NewValue(3.0)
	c := a.Sub(b)

	c.Backward()

	assertClose(t, c.Data, 2.0, "Subtraction result")
	assertClose(t, a.Grad, 1.0, "Gradient of a")
	assertClose(t, b.Grad, -1.0, "Gradient of b")
}

func TestDivision(t *testing.T) {
	a := NewValue(6.0)
	b := NewValue(2.0)
	c := a.Div(b)

	c.Backward()

	assertClose(t, c.Data, 3.0, "Division result")
	assertClose(t, a.Grad, 0.5, "Gradient of a")
	assertClose(t, b.Grad, -1.5, "Gradient of b")
}

func TestPower(t *testing.T) {
	a := NewValue(2.0)
	b := a.Pow(3.0)

	b.Backward()

	assertClose(t, b.Data, 8.0, "Power result")
	assertClose(t, a.Grad, 12.0, "Gradient of a (3*2^2)")
}

func TestExp(t *testing.T) {
	a := NewValue(1.0)
	b := a.Exp()

	b.Backward()

	assertClose(t, b.Data, math.E, "Exp result")
	assertClose(t, a.Grad, math.E, "Gradient of a")
}

func TestLog(t *testing.T) {
	a := NewValue(math.E)
	b := a.Log()

	b.Backward()

	assertClose(t, b.Data, 1.0, "Log result")
	assertClose(t, a.Grad, 1.0/math.E, "Gradient of a")
}

func TestTanh(t *testing.T) {
	a := NewValue(0.0)
	b := a.Tanh()

	b.Backward()

	assertClose(t, b.Data, 0.0, "Tanh(0)")
	assertClose(t, a.Grad, 1.0, "Gradient at 0")

	// Test at another point
	x := NewValue(1.0)
	y := x.Tanh()
	y.Backward()

	expectedTanh := math.Tanh(1.0)
	expectedGrad := 1.0 - expectedTanh*expectedTanh
	assertClose(t, y.Data, expectedTanh, "Tanh(1)")
	assertClose(t, x.Grad, expectedGrad, "Gradient at 1")
}

func TestSigmoid(t *testing.T) {
	a := NewValue(0.0)
	b := a.Sigmoid()

	b.Backward()

	assertClose(t, b.Data, 0.5, "Sigmoid(0)")
	assertClose(t, a.Grad, 0.25, "Gradient at 0 (sig*(1-sig))")
}

func TestReLU(t *testing.T) {
	// Positive input
	a := NewValue(2.0)
	b := a.ReLU()
	b.Backward()

	assertClose(t, b.Data, 2.0, "ReLU(2)")
	assertClose(t, a.Grad, 1.0, "Gradient for positive")

	// Negative input
	x := NewValue(-2.0)
	y := x.ReLU()
	y.Backward()

	assertClose(t, y.Data, 0.0, "ReLU(-2)")
	assertClose(t, x.Grad, 0.0, "Gradient for negative")
}

func TestChainRule(t *testing.T) {
	// Test chain rule: f(x,y) = (x + y) * (x - y)
	x := NewValue(3.0)
	y := NewValue(2.0)

	sum := x.Add(y)
	diff := x.Sub(y)
	f := sum.Mul(diff)

	f.Backward()

	// f = (x+y)*(x-y) = x^2 - y^2
	// df/dx = 2x = 6
	// df/dy = -2y = -4
	assertClose(t, f.Data, 5.0, "Function value")
	assertClose(t, x.Grad, 6.0, "Gradient x")
	assertClose(t, y.Grad, -4.0, "Gradient y")
}

func TestComplexExpression(t *testing.T) {
	// f(x) = x^2 + 2*x + 1 = (x+1)^2
	x := NewValue(2.0)

	xSquared := x.Pow(2.0)
	twoX := NewValue(2.0).Mul(x)
	f := xSquared.Add(twoX).Add(NewValue(1.0))

	f.Backward()

	// f(2) = 4 + 4 + 1 = 9
	// f'(x) = 2x + 2, f'(2) = 6
	assertClose(t, f.Data, 9.0, "Function value")
	assertClose(t, x.Grad, 6.0, "Gradient")
}

func TestNeuron(t *testing.T) {
	neuron := NewNeuron(3, false)
	inputs := []*Value{
		NewValue(1.0),
		NewValue(2.0),
		NewValue(3.0),
	}

	output := neuron.Forward(inputs)

	// Just check that it runs without error and produces a value
	if output == nil {
		t.Error("Neuron output is nil")
	}

	// Check parameters count (3 weights + 1 bias = 4)
	params := neuron.Parameters()
	if len(params) != 4 {
		t.Errorf("Expected 4 parameters, got %d", len(params))
	}
}

func TestLayer(t *testing.T) {
	layer := NewLayer(3, 2, true)
	inputs := []*Value{
		NewValue(1.0),
		NewValue(2.0),
		NewValue(3.0),
	}

	outputs := layer.Forward(inputs)

	// Check output size
	if len(outputs) != 2 {
		t.Errorf("Expected 2 outputs, got %d", len(outputs))
	}

	// Check parameters count (2 neurons * 4 params each = 8)
	params := layer.Parameters()
	if len(params) != 8 {
		t.Errorf("Expected 8 parameters, got %d", len(params))
	}
}

func TestMLP(t *testing.T) {
	// Create a small MLP: 2 inputs -> 3 hidden -> 1 output
	mlp := NewMLP(2, []int{3, 1})

	inputs := []*Value{
		NewValue(1.0),
		NewValue(2.0),
	}

	outputs := mlp.Forward(inputs)

	// Check output size
	if len(outputs) != 1 {
		t.Errorf("Expected 1 output, got %d", len(outputs))
	}

	// Check parameters count
	// First layer: 2 inputs * 3 neurons + 3 biases = 9
	// Second layer: 3 inputs * 1 neuron + 1 bias = 4
	// Total: 13
	params := mlp.Parameters()
	if len(params) != 13 {
		t.Errorf("Expected 13 parameters, got %d", len(params))
	}
}

func TestMSELoss(t *testing.T) {
	predictions := []*Value{
		NewValue(1.0),
		NewValue(2.0),
		NewValue(3.0),
	}
	targets := []*Value{
		NewValue(1.5),
		NewValue(2.0),
		NewValue(2.5),
	}

	loss := MSELoss(predictions, targets)

	// MSE = [(1-1.5)^2 + (2-2)^2 + (3-2.5)^2] / 3
	//     = [0.25 + 0 + 0.25] / 3
	//     = 0.5 / 3
	//     = 0.1666...
	expectedLoss := 0.166666666
	assertClose(t, loss.Data, expectedLoss, "MSE Loss")
}

func TestGradientAccumulation(t *testing.T) {
	x := NewValue(2.0)

	// Use x multiple times
	y1 := x.Mul(NewValue(3.0))
	y2 := x.Mul(NewValue(4.0))
	z := y1.Add(y2)

	z.Backward()

	// z = 3x + 4x = 7x
	// dz/dx = 7
	assertClose(t, z.Data, 14.0, "Function value")
	assertClose(t, x.Grad, 7.0, "Accumulated gradient")
}

func TestZeroGrad(t *testing.T) {
	x := NewValue(2.0)
	y := x.Pow(2.0)

	y.Backward()

	if x.Grad == 0.0 {
		t.Error("Gradient should not be zero after backward")
	}

	y.ZeroGrad()

	if x.Grad != 0.0 {
		t.Errorf("Gradient should be zero after ZeroGrad, got %.6f", x.Grad)
	}
}

func TestNegation(t *testing.T) {
	a := NewValue(5.0)
	b := a.Neg()

	b.Backward()

	assertClose(t, b.Data, -5.0, "Negation result")
	assertClose(t, a.Grad, -1.0, "Gradient of a")
}

func TestMultipleBackwardPasses(t *testing.T) {
	x := NewValue(2.0)
	y := x.Pow(2.0)

	// First backward pass
	y.Backward()
	firstGrad := x.Grad

	// Zero gradients
	y.ZeroGrad()

	// Second backward pass
	y.Backward()
	secondGrad := x.Grad

	assertClose(t, firstGrad, secondGrad, "Gradients should be same after zeroing")
	assertClose(t, secondGrad, 4.0, "Gradient value")
}
