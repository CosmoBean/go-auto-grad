package autograd

import (
	"math/rand"
)

// Module is the base interface for all neural network components
type Module interface {
	Parameters() []*Value
	ZeroGrad()
}

// Neuron represents a single neuron with weights and bias
type Neuron struct {
	Weights []*Value
	Bias    *Value
	NonLin  bool // whether to apply non-linearity (ReLU)
}

// NewNeuron creates a new neuron with nin inputs
func NewNeuron(nin int, nonlin bool) *Neuron {
	weights := make([]*Value, nin)
	for i := 0; i < nin; i++ {
		// Xavier/He initialization
		weights[i] = NewValue(rand.Float64()*2 - 1)
	}
	bias := NewValue(rand.Float64()*2 - 1)

	return &Neuron{
		Weights: weights,
		Bias:    bias,
		NonLin:  nonlin,
	}
}

// Forward performs forward pass through the neuron
func (n *Neuron) Forward(x []*Value) *Value {
	// w * x + b
	act := n.Bias
	for i, w := range n.Weights {
		act = act.Add(w.Mul(x[i]))
	}

	if n.NonLin {
		return act.ReLU()
	}
	return act
}

// Parameters returns all parameters of the neuron
func (n *Neuron) Parameters() []*Value {
	params := make([]*Value, len(n.Weights)+1)
	copy(params, n.Weights)
	params[len(params)-1] = n.Bias
	return params
}

// ZeroGrad zeros out all gradients
func (n *Neuron) ZeroGrad() {
	for _, p := range n.Parameters() {
		p.Grad = 0.0
	}
}

// Layer represents a layer of neurons
type Layer struct {
	Neurons []*Neuron
}

// NewLayer creates a new layer with nin inputs and nout neurons
func NewLayer(nin, nout int, nonlin bool) *Layer {
	neurons := make([]*Neuron, nout)
	for i := 0; i < nout; i++ {
		neurons[i] = NewNeuron(nin, nonlin)
	}
	return &Layer{Neurons: neurons}
}

// Forward performs forward pass through the layer
func (l *Layer) Forward(x []*Value) []*Value {
	outs := make([]*Value, len(l.Neurons))
	for i, neuron := range l.Neurons {
		outs[i] = neuron.Forward(x)
	}
	return outs
}

// Parameters returns all parameters of the layer
func (l *Layer) Parameters() []*Value {
	params := []*Value{}
	for _, neuron := range l.Neurons {
		params = append(params, neuron.Parameters()...)
	}
	return params
}

// ZeroGrad zeros out all gradients
func (l *Layer) ZeroGrad() {
	for _, neuron := range l.Neurons {
		neuron.ZeroGrad()
	}
}

// MLP (Multi-Layer Perceptron) represents a neural network
type MLP struct {
	Layers []*Layer
}

// NewMLP creates a new MLP with the given layer sizes
// Example: NewMLP(3, []int{4, 4, 1}) creates a network with:
// - 3 inputs
// - 2 hidden layers with 4 neurons each
// - 1 output neuron
func NewMLP(nin int, nouts []int) *MLP {
	sz := append([]int{nin}, nouts...)
	layers := make([]*Layer, len(nouts))

	for i := 0; i < len(nouts); i++ {
		// Apply non-linearity to all layers except the last one
		nonlin := i != len(nouts)-1
		layers[i] = NewLayer(sz[i], sz[i+1], nonlin)
	}

	return &MLP{Layers: layers}
}

// Forward performs forward pass through the entire network
func (m *MLP) Forward(x []*Value) []*Value {
	for _, layer := range m.Layers {
		x = layer.Forward(x)
	}
	return x
}

// Parameters returns all parameters of the network
func (m *MLP) Parameters() []*Value {
	params := []*Value{}
	for _, layer := range m.Layers {
		params = append(params, layer.Parameters()...)
	}
	return params
}

// ZeroGrad zeros out all gradients in the network
func (m *MLP) ZeroGrad() {
	for _, layer := range m.Layers {
		layer.ZeroGrad()
	}
}

// MSELoss computes mean squared error loss
func MSELoss(predictions, targets []*Value) *Value {
	loss := NewValue(0.0)
	for i := range predictions {
		diff := predictions[i].Sub(targets[i])
		loss = loss.Add(diff.Pow(2.0))
	}
	// Average the loss
	n := float64(len(predictions))
	return loss.Div(NewValue(n))
}

// BinaryCrossEntropyLoss computes binary cross-entropy loss
// predictions and targets should be between 0 and 1
func BinaryCrossEntropyLoss(predictions, targets []*Value) *Value {
	loss := NewValue(0.0)
	epsilon := 1e-7 // for numerical stability

	for i := range predictions {
		// -[y*log(p) + (1-y)*log(1-p)]
		pred := predictions[i]
		target := targets[i]

		// Clamp predictions to avoid log(0)
		predClamped := &Value{
			Data: clamp(pred.Data, epsilon, 1-epsilon),
			Grad: 0.0,
			prev: []*Value{pred},
			op:   "clamp",
		}
		predClamped.backward = func() {
			if pred.Data >= epsilon && pred.Data <= 1-epsilon {
				pred.Grad += predClamped.Grad
			}
		}

		term1 := target.Mul(predClamped.Log())
		oneMinusTarget := NewValue(1.0).Sub(target)
		oneMinusPred := NewValue(1.0).Sub(predClamped)
		term2 := oneMinusTarget.Mul(oneMinusPred.Log())

		loss = loss.Sub(term1.Add(term2))
	}

	// Average the loss
	n := float64(len(predictions))
	return loss.Div(NewValue(n))
}

// Helper function to clamp values
func clamp(x, min, max float64) float64 {
	if x < min {
		return min
	}
	if x > max {
		return max
	}
	return x
}
