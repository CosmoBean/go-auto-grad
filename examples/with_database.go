package main

import (
	"fmt"
	"math/rand"
	"os"
	"time"

	"github.com/CosmoBean/go-auto-grad/autograd"
	"github.com/CosmoBean/go-auto-grad/storage"
)

func main() {
	// Seed random number generator
	rand.Seed(time.Now().UnixNano())

	fmt.Println("=== Neural Network Training with Database Storage ===\n")

	// Create SQLite storage
	dbPath := "autograd_models.db"
	store, err := storage.NewSQLiteStorage(dbPath)
	if err != nil {
		fmt.Printf("Error creating storage: %v\n", err)
		return
	}
	defer store.Close()
	defer os.Remove(dbPath) // Clean up for demo

	// Initialize database
	if err := store.Initialize(); err != nil {
		fmt.Printf("Error initializing storage: %v\n", err)
		return
	}
	fmt.Println("Database initialized successfully")

	// XOR dataset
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

	// Create MLP: 2 inputs -> 8 hidden -> 1 output
	fmt.Println("\nCreating neural network...")
	model := autograd.NewMLP(2, []int{8, 1})
	fmt.Printf("Model created with %d parameters\n", len(model.Parameters()))

	// Create model metadata
	modelID := fmt.Sprintf("xor-model-%d", time.Now().Unix())
	metadata := &storage.ModelMetadata{
		ID:             modelID,
		Name:           "XOR Classifier",
		Description:    "Simple XOR problem classifier with one hidden layer",
		Architecture:   "MLP(2 -> 8 -> 1)",
		ParameterCount: len(model.Parameters()),
		Tags: map[string]string{
			"task":       "classification",
			"dataset":    "xor",
			"activation": "relu",
		},
	}

	// Training parameters
	learningRate := 0.1
	epochs := 100

	fmt.Printf("\nTraining model '%s' for %d epochs...\n", metadata.Name, epochs)
	fmt.Println("Epoch\tLoss\t\tAccuracy")
	fmt.Println("-----\t----\t\t--------")

	// Training loop with metrics tracking
	for epoch := 0; epoch < epochs; epoch++ {
		// Forward pass for all samples
		totalLoss := autograd.NewValue(0.0)
		correct := 0

		for i := range trainData {
			// Forward pass
			pred := model.Forward(trainData[i])

			// Compute loss (MSE)
			diff := pred[0].Sub(trainTargets[i][0])
			loss := diff.Pow(2.0)
			totalLoss = totalLoss.Add(loss)

			// Calculate accuracy
			predClass := 0.0
			if pred[0].Data > 0.5 {
				predClass = 1.0
			}
			if predClass == trainTargets[i][0].Data {
				correct++
			}
		}

		// Average loss
		avgLoss := totalLoss.Div(autograd.NewValue(float64(len(trainData))))
		accuracy := float64(correct) / float64(len(trainData))

		// Save metrics to database every 10 epochs
		if epoch%10 == 0 || epoch == epochs-1 {
			metric := &storage.TrainingMetric{
				ModelID:   modelID,
				Epoch:     epoch,
				Loss:      avgLoss.Data,
				Accuracy:  accuracy,
				Timestamp: time.Now(),
				Metadata: map[string]interface{}{
					"learning_rate": learningRate,
					"batch_size":    len(trainData),
				},
			}

			if err := store.SaveMetric(metric); err != nil {
				fmt.Printf("Warning: failed to save metric: %v\n", err)
			}

			fmt.Printf("%d\t%.6f\t%.1f%%\n", epoch, avgLoss.Data, accuracy*100)
		}

		// Zero gradients
		model.ZeroGrad()

		// Backward pass
		avgLoss.Backward()

		// Update parameters (SGD)
		for _, p := range model.Parameters() {
			p.Data -= learningRate * p.Grad
		}
	}

	// Save the trained model
	fmt.Println("\nSaving trained model to database...")
	snapshot := storage.SerializeModel(model, metadata)
	if err := store.SaveModel(snapshot); err != nil {
		fmt.Printf("Error saving model: %v\n", err)
		return
	}
	fmt.Printf("Model saved with ID: %s\n", modelID)

	// Test the trained model
	fmt.Println("\n=== Testing Trained Model ===")
	fmt.Println("Input\t\tTarget\tPrediction\tCorrect")
	fmt.Println("-----\t\t------\t----------\t-------")

	correct := 0
	for i := range trainData {
		pred := model.Forward(trainData[i])
		predValue := pred[0].Data
		targetValue := trainTargets[i][0].Data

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
	fmt.Printf("\nFinal Accuracy: %.1f%%\n", accuracy)

	// Demonstrate loading the model back
	fmt.Println("\n=== Loading Model from Database ===")
	loadedSnapshot, err := store.LoadModel(modelID)
	if err != nil {
		fmt.Printf("Error loading model: %v\n", err)
		return
	}

	fmt.Printf("Loaded model: %s\n", loadedSnapshot.Metadata.Name)
	fmt.Printf("Description: %s\n", loadedSnapshot.Metadata.Description)
	fmt.Printf("Architecture: %s\n", loadedSnapshot.Metadata.Architecture)
	fmt.Printf("Parameters: %d\n", len(loadedSnapshot.Parameters))
	fmt.Printf("Tags: %v\n", loadedSnapshot.Metadata.Tags)

	// Deserialize the model
	loadedModel := storage.DeserializeModel(loadedSnapshot)
	fmt.Println("\nTesting loaded model...")

	// Test loaded model on one sample
	testInput := []*autograd.Value{
		autograd.NewValue(1.0),
		autograd.NewValue(0.0),
	}
	testPred := loadedModel.Forward(testInput)
	fmt.Printf("Input: [1, 0], Prediction: %.4f (expected ~1.0)\n", testPred[0].Data)

	// Retrieve and display training metrics
	fmt.Println("\n=== Training History ===")
	metrics, err := store.GetMetrics(modelID)
	if err != nil {
		fmt.Printf("Error retrieving metrics: %v\n", err)
		return
	}

	fmt.Printf("Retrieved %d metrics from database\n", len(metrics))
	fmt.Println("Epoch\tLoss\t\tAccuracy")
	fmt.Println("-----\t----\t\t--------")
	for _, m := range metrics {
		fmt.Printf("%d\t%.6f\t%.1f%%\n", m.Epoch, m.Loss, m.Accuracy*100)
	}

	// List all models
	fmt.Println("\n=== All Saved Models ===")
	models, err := store.ListModels()
	if err != nil {
		fmt.Printf("Error listing models: %v\n", err)
		return
	}

	for _, m := range models {
		fmt.Printf("- %s (%s)\n", m.Name, m.ID)
		fmt.Printf("  Created: %s\n", m.CreatedAt.Format("2006-01-02 15:04:05"))
		fmt.Printf("  Parameters: %d\n", m.ParameterCount)
	}

	fmt.Println("\n=== Demo Complete ===")
	fmt.Printf("Database file: %s\n", dbPath)
	fmt.Println("Note: Database file will be automatically cleaned up")
}
