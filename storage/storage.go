package storage

import (
	"time"

	"github.com/CosmoBean/go-auto-grad/autograd"
)

// ModelStorage defines the interface for storing and retrieving models
type ModelStorage interface {
	// Initialize the storage (create tables, etc.)
	Initialize() error

	// Close the storage connection
	Close() error

	// SaveModel saves a model with metadata
	SaveModel(model *ModelSnapshot) error

	// LoadModel loads a model by ID
	LoadModel(id string) (*ModelSnapshot, error)

	// ListModels lists all saved models
	ListModels() ([]*ModelMetadata, error)

	// SaveMetric saves a training metric
	SaveMetric(metric *TrainingMetric) error

	// GetMetrics retrieves metrics for a specific model
	GetMetrics(modelID string) ([]*TrainingMetric, error)

	// DeleteModel deletes a model and its metrics
	DeleteModel(id string) error
}

// ModelMetadata contains metadata about a saved model
type ModelMetadata struct {
	ID             string
	Name           string
	Description    string
	Architecture   string
	CreatedAt      time.Time
	UpdatedAt      time.Time
	ParameterCount int
	Tags           map[string]string
}

// ModelSnapshot represents a complete model state
type ModelSnapshot struct {
	Metadata   *ModelMetadata
	Parameters []float64
	LayerSizes []int
}

// TrainingMetric represents a single training metric
type TrainingMetric struct {
	ID        int64
	ModelID   string
	Epoch     int
	Loss      float64
	Accuracy  float64
	Timestamp time.Time
	Metadata  map[string]interface{}
}

// SerializeModel converts an MLP to a ModelSnapshot
func SerializeModel(mlp *autograd.MLP, metadata *ModelMetadata) *ModelSnapshot {
	params := mlp.Parameters()
	paramValues := make([]float64, len(params))
	for i, p := range params {
		paramValues[i] = p.Data
	}

	// Extract layer sizes
	layerSizes := make([]int, len(mlp.Layers)+1)
	if len(mlp.Layers) > 0 {
		layerSizes[0] = len(mlp.Layers[0].Neurons[0].Weights)
		for i, layer := range mlp.Layers {
			layerSizes[i+1] = len(layer.Neurons)
		}
	}

	return &ModelSnapshot{
		Metadata:   metadata,
		Parameters: paramValues,
		LayerSizes: layerSizes,
	}
}

// DeserializeModel converts a ModelSnapshot to an MLP
func DeserializeModel(snapshot *ModelSnapshot) *autograd.MLP {
	if len(snapshot.LayerSizes) < 2 {
		return nil
	}

	// Reconstruct the MLP architecture
	nin := snapshot.LayerSizes[0]
	nouts := snapshot.LayerSizes[1:]
	mlp := autograd.NewMLP(nin, nouts)

	// Restore parameters
	params := mlp.Parameters()
	if len(params) == len(snapshot.Parameters) {
		for i, p := range params {
			p.Data = snapshot.Parameters[i]
		}
	}

	return mlp
}
