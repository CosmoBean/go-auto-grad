package storage

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/CosmoBean/go-auto-grad/autograd"
)

// Test SQLite storage
func TestSQLiteStorage(t *testing.T) {
	// Create temporary database
	dbPath := "test_autograd.db"
	defer os.Remove(dbPath)

	store, err := NewSQLiteStorage(dbPath)
	if err != nil {
		t.Fatalf("Failed to create storage: %v", err)
	}
	defer store.Close()

	// Initialize
	if err := store.Initialize(); err != nil {
		t.Fatalf("Failed to initialize storage: %v", err)
	}

	// Run common storage tests
	testStorageOperations(t, store)
}

// Test model serialization and deserialization
func TestModelSerialization(t *testing.T) {
	// Create a simple MLP
	mlp := autograd.NewMLP(3, []int{4, 2})

	// Modify some parameters to known values
	params := mlp.Parameters()
	for i := 0; i < len(params) && i < 5; i++ {
		params[i].Data = float64(i) * 1.5
	}

	// Create metadata
	metadata := &ModelMetadata{
		ID:          "test-model",
		Name:        "Test Model",
		Description: "A test model",
		Tags: map[string]string{
			"test": "true",
		},
	}

	// Serialize
	snapshot := SerializeModel(mlp, metadata)

	if snapshot == nil {
		t.Fatal("Snapshot is nil")
	}

	if len(snapshot.Parameters) != len(params) {
		t.Errorf("Expected %d parameters, got %d", len(params), len(snapshot.Parameters))
	}

	// Verify parameters were serialized correctly
	for i := 0; i < len(params) && i < 5; i++ {
		if snapshot.Parameters[i] != params[i].Data {
			t.Errorf("Parameter %d mismatch: expected %.4f, got %.4f",
				i, params[i].Data, snapshot.Parameters[i])
		}
	}

	// Deserialize
	restored := DeserializeModel(snapshot)

	if restored == nil {
		t.Fatal("Restored model is nil")
	}

	// Verify structure
	if len(restored.Layers) != len(mlp.Layers) {
		t.Errorf("Expected %d layers, got %d", len(mlp.Layers), len(restored.Layers))
	}

	// Verify parameters were restored
	restoredParams := restored.Parameters()
	if len(restoredParams) != len(params) {
		t.Errorf("Expected %d parameters, got %d", len(params), len(restoredParams))
	}

	for i := 0; i < len(params) && i < 5; i++ {
		if restoredParams[i].Data != params[i].Data {
			t.Errorf("Restored parameter %d mismatch: expected %.4f, got %.4f",
				i, params[i].Data, restoredParams[i].Data)
		}
	}
}

// Common storage operation tests
func testStorageOperations(t *testing.T, store ModelStorage) {
	// Test 1: Save and load model
	t.Run("SaveAndLoadModel", func(t *testing.T) {
		mlp := autograd.NewMLP(2, []int{3, 1})
		metadata := &ModelMetadata{
			ID:           "model-1",
			Name:         "Test Model 1",
			Description:  "A test model",
			Architecture: "MLP(2->3->1)",
			Tags: map[string]string{
				"type": "mlp",
			},
		}

		snapshot := SerializeModel(mlp, metadata)

		// Save model
		if err := store.SaveModel(snapshot); err != nil {
			t.Fatalf("Failed to save model: %v", err)
		}

		// Load model
		loaded, err := store.LoadModel("model-1")
		if err != nil {
			t.Fatalf("Failed to load model: %v", err)
		}

		if loaded.Metadata.ID != "model-1" {
			t.Errorf("Expected ID 'model-1', got '%s'", loaded.Metadata.ID)
		}

		if loaded.Metadata.Name != "Test Model 1" {
			t.Errorf("Expected name 'Test Model 1', got '%s'", loaded.Metadata.Name)
		}

		if len(loaded.Parameters) != len(snapshot.Parameters) {
			t.Errorf("Expected %d parameters, got %d",
				len(snapshot.Parameters), len(loaded.Parameters))
		}
	})

	// Test 2: List models
	t.Run("ListModels", func(t *testing.T) {
		models, err := store.ListModels()
		if err != nil {
			t.Fatalf("Failed to list models: %v", err)
		}

		if len(models) < 1 {
			t.Error("Expected at least 1 model")
		}

		found := false
		for _, m := range models {
			if m.ID == "model-1" {
				found = true
				break
			}
		}

		if !found {
			t.Error("Expected to find 'model-1' in list")
		}
	})

	// Test 3: Save and retrieve metrics
	t.Run("SaveAndRetrieveMetrics", func(t *testing.T) {
		metric1 := &TrainingMetric{
			ModelID:   "model-1",
			Epoch:     0,
			Loss:      0.5,
			Accuracy:  0.75,
			Timestamp: time.Now(),
			Metadata: map[string]interface{}{
				"learning_rate": 0.01,
			},
		}

		metric2 := &TrainingMetric{
			ModelID:   "model-1",
			Epoch:     1,
			Loss:      0.3,
			Accuracy:  0.85,
			Timestamp: time.Now(),
		}

		// Save metrics
		if err := store.SaveMetric(metric1); err != nil {
			t.Fatalf("Failed to save metric 1: %v", err)
		}

		if err := store.SaveMetric(metric2); err != nil {
			t.Fatalf("Failed to save metric 2: %v", err)
		}

		// Retrieve metrics
		metrics, err := store.GetMetrics("model-1")
		if err != nil {
			t.Fatalf("Failed to get metrics: %v", err)
		}

		if len(metrics) < 2 {
			t.Errorf("Expected at least 2 metrics, got %d", len(metrics))
		}

		// Verify order (should be sorted by epoch)
		if len(metrics) >= 2 {
			if metrics[0].Epoch > metrics[1].Epoch {
				t.Error("Metrics not sorted by epoch")
			}
		}

		// Verify values
		if len(metrics) > 0 {
			if metrics[0].Loss != 0.5 {
				t.Errorf("Expected loss 0.5, got %.2f", metrics[0].Loss)
			}
			if metrics[0].Accuracy != 0.75 {
				t.Errorf("Expected accuracy 0.75, got %.2f", metrics[0].Accuracy)
			}
		}
	})

	// Test 4: Update model
	t.Run("UpdateModel", func(t *testing.T) {
		// Load existing model
		loaded, err := store.LoadModel("model-1")
		if err != nil {
			t.Fatalf("Failed to load model: %v", err)
		}

		// Modify metadata
		loaded.Metadata.Description = "Updated description"
		loaded.Metadata.Tags["updated"] = "true"

		// Save updated model
		if err := store.SaveModel(loaded); err != nil {
			t.Fatalf("Failed to update model: %v", err)
		}

		// Load again and verify
		updated, err := store.LoadModel("model-1")
		if err != nil {
			t.Fatalf("Failed to load updated model: %v", err)
		}

		if updated.Metadata.Description != "Updated description" {
			t.Errorf("Expected updated description, got '%s'", updated.Metadata.Description)
		}

		if updated.Metadata.Tags["updated"] != "true" {
			t.Error("Expected 'updated' tag to be 'true'")
		}
	})

	// Test 5: Delete model
	t.Run("DeleteModel", func(t *testing.T) {
		// Save a new model
		mlp := autograd.NewMLP(2, []int{2, 1})
		metadata := &ModelMetadata{
			ID:   "model-to-delete",
			Name: "Delete Me",
		}
		snapshot := SerializeModel(mlp, metadata)

		if err := store.SaveModel(snapshot); err != nil {
			t.Fatalf("Failed to save model: %v", err)
		}

		// Save a metric for this model
		metric := &TrainingMetric{
			ModelID:   "model-to-delete",
			Epoch:     0,
			Loss:      0.1,
			Accuracy:  0.9,
			Timestamp: time.Now(),
		}
		if err := store.SaveMetric(metric); err != nil {
			t.Fatalf("Failed to save metric: %v", err)
		}

		// Delete the model
		if err := store.DeleteModel("model-to-delete"); err != nil {
			t.Fatalf("Failed to delete model: %v", err)
		}

		// Verify it's gone
		_, err := store.LoadModel("model-to-delete")
		if err == nil {
			t.Error("Expected error when loading deleted model")
		}

		// Verify metrics are also gone
		metrics, err := store.GetMetrics("model-to-delete")
		if err != nil {
			t.Fatalf("Failed to get metrics: %v", err)
		}

		if len(metrics) != 0 {
			t.Errorf("Expected 0 metrics after deletion, got %d", len(metrics))
		}
	})

	// Test 6: Non-existent model
	t.Run("LoadNonExistentModel", func(t *testing.T) {
		_, err := store.LoadModel("non-existent-id")
		if err == nil {
			t.Error("Expected error when loading non-existent model")
		}
	})
}

// Benchmark model serialization
func BenchmarkModelSerialization(b *testing.B) {
	mlp := autograd.NewMLP(10, []int{20, 20, 5})
	metadata := &ModelMetadata{
		ID:   "bench-model",
		Name: "Benchmark Model",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = SerializeModel(mlp, metadata)
	}
}

// Benchmark model deserialization
func BenchmarkModelDeserialization(b *testing.B) {
	mlp := autograd.NewMLP(10, []int{20, 20, 5})
	metadata := &ModelMetadata{
		ID:   "bench-model",
		Name: "Benchmark Model",
	}
	snapshot := SerializeModel(mlp, metadata)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = DeserializeModel(snapshot)
	}
}

// Test PostgreSQL storage (integration test)
func TestPostgresStorage(t *testing.T) {
	// Get connection string from environment
	host := os.Getenv("POSTGRES_HOST")
	if host == "" {
		host = "localhost"
	}

	port := os.Getenv("POSTGRES_PORT")
	if port == "" {
		port = "5432"
	}

	user := os.Getenv("POSTGRES_USER")
	if user == "" {
		user = "autograd"
	}

	password := os.Getenv("POSTGRES_PASSWORD")
	if password == "" {
		password = "autograd_secret"
	}

	dbname := os.Getenv("POSTGRES_DB")
	if dbname == "" {
		dbname = "autograd_test"
	}

	sslmode := os.Getenv("POSTGRES_SSLMODE")
	if sslmode == "" {
		sslmode = "disable"
	}

	connStr := fmt.Sprintf("host=%s port=%s user=%s password=%s dbname=%s sslmode=%s",
		host, port, user, password, dbname, sslmode)

	// Try to connect to PostgreSQL
	store, err := NewPostgresStorage(connStr)
	if err != nil {
		t.Skipf("Skipping PostgreSQL tests: %v (use docker-compose up -d postgres to start)", err)
		return
	}
	defer store.Close()

	// Initialize
	if err := store.Initialize(); err != nil {
		t.Fatalf("Failed to initialize storage: %v", err)
	}

	// Clean up any existing test data
	_ = store.DeleteModel("model-1")
	_ = store.DeleteModel("model-to-delete")

	// Run common storage tests
	testStorageOperations(t, store)

	// Clean up after tests
	_ = store.DeleteModel("model-1")
	_ = store.DeleteModel("model-to-delete")
}

// Test PostgreSQL specific features
func TestPostgresJSONBFeatures(t *testing.T) {
	// Get connection string from environment
	host := os.Getenv("POSTGRES_HOST")
	if host == "" {
		t.Skip("Skipping PostgreSQL JSONB tests: POSTGRES_HOST not set")
	}

	port := os.Getenv("POSTGRES_PORT")
	if port == "" {
		port = "5432"
	}

	connStr := fmt.Sprintf("host=%s port=%s user=%s password=%s dbname=%s sslmode=%s",
		host, port,
		getEnvOrDefault("POSTGRES_USER", "autograd"),
		getEnvOrDefault("POSTGRES_PASSWORD", "autograd_secret"),
		getEnvOrDefault("POSTGRES_DB", "autograd_test"),
		getEnvOrDefault("POSTGRES_SSLMODE", "disable"))

	store, err := NewPostgresStorage(connStr)
	if err != nil {
		t.Skipf("Skipping PostgreSQL JSONB tests: %v", err)
		return
	}
	defer store.Close()

	if err := store.Initialize(); err != nil {
		t.Fatalf("Failed to initialize storage: %v", err)
	}

	// Test saving model with complex tags
	mlp := autograd.NewMLP(2, []int{3, 1})
	metadata := &ModelMetadata{
		ID:          "jsonb-test",
		Name:        "JSONB Test Model",
		Description: "Testing PostgreSQL JSONB features",
		Tags: map[string]string{
			"version":     "1.0.0",
			"environment": "test",
			"framework":   "go-autograd",
			"author":      "test-user",
		},
	}

	snapshot := SerializeModel(mlp, metadata)
	if err := store.SaveModel(snapshot); err != nil {
		t.Fatalf("Failed to save model: %v", err)
	}

	// Load and verify tags
	loaded, err := store.LoadModel("jsonb-test")
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}

	if len(loaded.Metadata.Tags) != 4 {
		t.Errorf("Expected 4 tags, got %d", len(loaded.Metadata.Tags))
	}

	if loaded.Metadata.Tags["version"] != "1.0.0" {
		t.Errorf("Expected version '1.0.0', got '%s'", loaded.Metadata.Tags["version"])
	}

	// Clean up
	_ = store.DeleteModel("jsonb-test")
}

// Helper function to get environment variable with default
func getEnvOrDefault(key, defaultValue string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return defaultValue
}
