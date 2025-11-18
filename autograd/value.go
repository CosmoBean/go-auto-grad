package autograd

import (
	"fmt"
	"math"
)

// Value represents a scalar value in the computational graph with automatic differentiation support
type Value struct {
	Data     float64         // The actual value
	Grad     float64         // Gradient of this value
	backward func()          // Function to propagate gradients backward
	prev     []*Value        // Previous values in the computational graph
	op       string          // Operation that produced this value (for debugging)
	label    string          // Optional label for visualization
}

// NewValue creates a new Value with the given data
func NewValue(data float64) *Value {
	return &Value{
		Data:     data,
		Grad:     0.0,
		backward: func() {},
		prev:     []*Value{},
		op:       "",
		label:    "",
	}
}

// SetLabel sets a label for this value (useful for debugging)
func (v *Value) SetLabel(label string) *Value {
	v.label = label
	return v
}

// String returns a string representation of the Value
func (v *Value) String() string {
	if v.label != "" {
		return fmt.Sprintf("Value(data=%.4f, grad=%.4f, label=%s)", v.Data, v.Grad, v.label)
	}
	return fmt.Sprintf("Value(data=%.4f, grad=%.4f)", v.Data, v.Grad)
}

// Add performs addition: v + other
func (v *Value) Add(other *Value) *Value {
	out := &Value{
		Data: v.Data + other.Data,
		Grad: 0.0,
		prev: []*Value{v, other},
		op:   "+",
	}

	out.backward = func() {
		v.Grad += out.Grad
		other.Grad += out.Grad
	}

	return out
}

// Mul performs multiplication: v * other
func (v *Value) Mul(other *Value) *Value {
	out := &Value{
		Data: v.Data * other.Data,
		Grad: 0.0,
		prev: []*Value{v, other},
		op:   "*",
	}

	out.backward = func() {
		v.Grad += other.Data * out.Grad
		other.Grad += v.Data * out.Grad
	}

	return out
}

// Pow raises the value to the power of n: v^n
func (v *Value) Pow(n float64) *Value {
	out := &Value{
		Data: math.Pow(v.Data, n),
		Grad: 0.0,
		prev: []*Value{v},
		op:   fmt.Sprintf("**%.2f", n),
	}

	out.backward = func() {
		v.Grad += n * math.Pow(v.Data, n-1) * out.Grad
	}

	return out
}

// Neg returns the negation of the value: -v
func (v *Value) Neg() *Value {
	return v.Mul(NewValue(-1.0))
}

// Sub performs subtraction: v - other
func (v *Value) Sub(other *Value) *Value {
	return v.Add(other.Neg())
}

// Div performs division: v / other
func (v *Value) Div(other *Value) *Value {
	return v.Mul(other.Pow(-1.0))
}

// Exp returns e^v
func (v *Value) Exp() *Value {
	x := v.Data
	out := &Value{
		Data: math.Exp(x),
		Grad: 0.0,
		prev: []*Value{v},
		op:   "exp",
	}

	out.backward = func() {
		v.Grad += out.Data * out.Grad
	}

	return out
}

// Log returns natural logarithm of v
func (v *Value) Log() *Value {
	out := &Value{
		Data: math.Log(v.Data),
		Grad: 0.0,
		prev: []*Value{v},
		op:   "log",
	}

	out.backward = func() {
		v.Grad += (1.0 / v.Data) * out.Grad
	}

	return out
}

// Tanh returns the hyperbolic tangent of v
func (v *Value) Tanh() *Value {
	x := v.Data
	t := (math.Exp(2*x) - 1) / (math.Exp(2*x) + 1)
	out := &Value{
		Data: t,
		Grad: 0.0,
		prev: []*Value{v},
		op:   "tanh",
	}

	out.backward = func() {
		v.Grad += (1 - t*t) * out.Grad
	}

	return out
}

// Sigmoid returns the sigmoid activation: 1 / (1 + e^(-v))
func (v *Value) Sigmoid() *Value {
	sig := 1.0 / (1.0 + math.Exp(-v.Data))
	out := &Value{
		Data: sig,
		Grad: 0.0,
		prev: []*Value{v},
		op:   "sigmoid",
	}

	out.backward = func() {
		v.Grad += sig * (1 - sig) * out.Grad
	}

	return out
}

// ReLU returns the Rectified Linear Unit activation: max(0, v)
func (v *Value) ReLU() *Value {
	out := &Value{
		Data: math.Max(0, v.Data),
		Grad: 0.0,
		prev: []*Value{v},
		op:   "ReLU",
	}

	out.backward = func() {
		if v.Data > 0 {
			v.Grad += out.Grad
		}
	}

	return out
}

// buildTopo performs topological sort of the computational graph
func buildTopo(v *Value) []*Value {
	topo := []*Value{}
	visited := make(map[*Value]bool)

	var buildTopoHelper func(*Value)
	buildTopoHelper = func(v *Value) {
		if !visited[v] {
			visited[v] = true
			for _, child := range v.prev {
				buildTopoHelper(child)
			}
			topo = append(topo, v)
		}
	}

	buildTopoHelper(v)
	return topo
}

// Backward performs backpropagation to compute gradients
func (v *Value) Backward() {
	// Build topological order
	topo := buildTopo(v)

	// Initialize gradient of output to 1
	v.Grad = 1.0

	// Go through nodes in reverse topological order and apply chain rule
	for i := len(topo) - 1; i >= 0; i-- {
		topo[i].backward()
	}
}

// ZeroGrad zeros out all gradients
func (v *Value) ZeroGrad() {
	topo := buildTopo(v)
	for _, node := range topo {
		node.Grad = 0.0
	}
}
