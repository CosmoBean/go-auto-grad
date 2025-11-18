package main

import (
	"fmt"
	"math/rand"
	"time"

	"github.com/CosmoBean/go-auto-grad/autograd"
)

func main() {
	// Seed random number generator
	rand.Seed(time.Now().UnixNano())

	fmt.Println("=== Training Neural Network on XOR Problem ===\n")

	// XOR dataset
	// Input: [x1, x2], Output: x1 XOR x2
	trainData := [][]*autograd.Value{
		{autograd.NewValue(0.0), autograd.NewValue(0.0)},
		{autograd.NewValue(0.0), autograd.NewValue(1.0)},
		{autograd.NewValue(1.0), autograd.NewValue(0.0)},
		{autograd.NewValue(1.0), autograd.NewValue(1.0)},
	}

	trainTargets := [][]*autograd.Value{
		{autograd.NewValue(0.0)},
		{autograd.NewValue(1.0)},
		{autograd.NewValue(1.0)},
		{autograd.NewValue(0.0)},
	}

	// Create MLP: 2 inputs -> 4 hidden -> 4 hidden -> 1 output
	model := autograd.NewMLP(2, []int{4, 4, 1})
	fmt.Printf("Model created with %d parameters\n\n", len(model.Parameters()))

	// Training parameters
	learningRate := 0.1
	epochs := 100

	fmt.Println("Training...")
	fmt.Println("Epoch\tLoss")
	fmt.Println("-----\t----")

	// Training loop
	for epoch := 0; epoch < epochs; epoch++ {
		// Forward pass for all samples
		totalLoss := autograd.NewValue(0.0)

		for i := range trainData {
			// Forward pass
			pred := model.Forward(trainData[i])

			// Compute loss (MSE)
			diff := pred[0].Sub(trainTargets[i][0])
			loss := diff.Pow(2.0)
			totalLoss = totalLoss.Add(loss)
		}

		// Average loss
		avgLoss := totalLoss.Div(autograd.NewValue(float64(len(trainData))))

		// Zero gradients
		model.ZeroGrad()

		// Backward pass
		avgLoss.Backward()

		// Update parameters (SGD)
		for _, p := range model.Parameters() {
			p.Data -= learningRate * p.Grad
		}

		// Print progress
		if epoch%10 == 0 || epoch == epochs-1 {
			fmt.Printf("%d\t%.6f\n", epoch, avgLoss.Data)
		}
	}

	// Test the trained model
	fmt.Println("\n=== Testing Trained Model ===")
	fmt.Println("Input\t\tTarget\tPrediction\tCorrect")
	fmt.Println("-----\t\t------\t----------\t-------")

	correct := 0
	for i := range trainData {
		pred := model.Forward(trainData[i])
		predValue := pred[0].Data
		targetValue := trainTargets[i][0].Data

		// Round to nearest integer for classification
		predClass := 0.0
		if predValue > 0.5 {
			predClass = 1.0
		}

		isCorrect := predClass == targetValue
		if isCorrect {
			correct++
		}

		fmt.Printf("[%.0f, %.0f]\t%.0f\t%.4f\t\t%v\n",
			trainData[i][0].Data,
			trainData[i][1].Data,
			targetValue,
			predValue,
			isCorrect)
	}

	accuracy := float64(correct) / float64(len(trainData)) * 100
	fmt.Printf("\nAccuracy: %.1f%%\n", accuracy)
}
