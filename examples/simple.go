package main

import (
	"fmt"
	"github.com/CosmoBean/go-auto-grad/autograd"
)

func main() {
	fmt.Println("=== Go Autograd Simple Example ===\n")

	// Example 1: Basic operations and gradients
	fmt.Println("Example 1: Basic Operations")
	fmt.Println("-----------------------------")
	a := autograd.NewValue(2.0).SetLabel("a")
	b := autograd.NewValue(3.0).SetLabel("b")

	// c = a + b
	c := a.Add(b).SetLabel("c")
	fmt.Printf("a = %s\n", a)
	fmt.Printf("b = %s\n", b)
	fmt.Printf("c = a + b = %s\n\n", c)

	// d = a * b
	d := a.Mul(b).SetLabel("d")
	fmt.Printf("d = a * b = %s\n\n", d)

	// e = c * d
	e := c.Mul(d).SetLabel("e")
	fmt.Printf("e = c * d = %s\n\n", e)

	// Backward pass
	e.Backward()
	fmt.Println("After backward pass:")
	fmt.Printf("de/de = %s\n", e)
	fmt.Printf("de/da = %.4f\n", a.Grad)
	fmt.Printf("de/db = %.4f\n\n", b.Grad)

	// Example 2: Power and exponential
	fmt.Println("Example 2: Power and Exponential")
	fmt.Println("----------------------------------")
	x := autograd.NewValue(2.0).SetLabel("x")
	y := x.Pow(3.0).SetLabel("y")
	fmt.Printf("x = %s\n", x)
	fmt.Printf("y = x^3 = %s\n\n", y)

	y.Backward()
	fmt.Println("After backward pass:")
	fmt.Printf("dy/dx = %.4f (expected 3*x^2 = 12.0)\n\n", x.Grad)

	// Example 3: Activation functions
	fmt.Println("Example 3: Activation Functions")
	fmt.Println("--------------------------------")

	// ReLU
	z1 := autograd.NewValue(2.0).SetLabel("z1")
	relu1 := z1.ReLU().SetLabel("relu1")
	fmt.Printf("ReLU(2.0) = %s\n", relu1)

	z2 := autograd.NewValue(-2.0).SetLabel("z2")
	relu2 := z2.ReLU().SetLabel("relu2")
	fmt.Printf("ReLU(-2.0) = %s\n\n", relu2)

	// Sigmoid
	s := autograd.NewValue(0.0).SetLabel("s")
	sig := s.Sigmoid().SetLabel("sigmoid")
	fmt.Printf("Sigmoid(0.0) = %s\n\n", sig)

	// Tanh
	t := autograd.NewValue(0.0).SetLabel("t")
	tanh := t.Tanh().SetLabel("tanh")
	fmt.Printf("Tanh(0.0) = %s\n\n", tanh)

	// Example 4: More complex expression
	fmt.Println("Example 4: Complex Expression")
	fmt.Println("-------------------------------")
	// f(x,y) = (x + y) * (x - y)^2
	x = autograd.NewValue(3.0).SetLabel("x")
	y = autograd.NewValue(2.0).SetLabel("y")

	sum := x.Add(y).SetLabel("x+y")
	diff := x.Sub(y).SetLabel("x-y")
	diffSquared := diff.Pow(2.0).SetLabel("(x-y)^2")
	f := sum.Mul(diffSquared).SetLabel("f")

	fmt.Printf("f(x,y) = (x + y) * (x - y)^2\n")
	fmt.Printf("x = %.4f, y = %.4f\n", x.Data, y.Data)
	fmt.Printf("f = %s\n\n", f)

	f.Backward()
	fmt.Println("Gradients:")
	fmt.Printf("df/dx = %.4f\n", x.Grad)
	fmt.Printf("df/dy = %.4f\n\n", y.Grad)

	// Example 5: Neuron
	fmt.Println("Example 5: Single Neuron")
	fmt.Println("-------------------------")
	neuron := autograd.NewNeuron(3, true)
	inputs := []*autograd.Value{
		autograd.NewValue(1.0),
		autograd.NewValue(2.0),
		autograd.NewValue(3.0),
	}
	output := neuron.Forward(inputs)
	fmt.Printf("Neuron output: %.4f\n", output.Data)
	fmt.Printf("Number of parameters: %d\n", len(neuron.Parameters()))
}
