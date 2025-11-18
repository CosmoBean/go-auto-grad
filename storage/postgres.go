package storage

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	_ "github.com/lib/pq"
)

// PostgresStorage implements ModelStorage using PostgreSQL
type PostgresStorage struct {
	db *sql.DB
}

// NewPostgresStorage creates a new PostgreSQL storage instance
// connectionString format: "host=localhost port=5432 user=postgres password=secret dbname=autograd sslmode=disable"
func NewPostgresStorage(connectionString string) (*PostgresStorage, error) {
	db, err := sql.Open("postgres", connectionString)
	if err != nil {
		return nil, fmt.Errorf("failed to open database: %w", err)
	}

	// Test connection
	if err := db.Ping(); err != nil {
		return nil, fmt.Errorf("failed to ping database: %w", err)
	}

	storage := &PostgresStorage{db: db}
	return storage, nil
}

// Initialize creates the necessary tables
func (s *PostgresStorage) Initialize() error {
	schema := `
	CREATE TABLE IF NOT EXISTS models (
		id TEXT PRIMARY KEY,
		name TEXT NOT NULL,
		description TEXT,
		architecture TEXT,
		created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		parameter_count INTEGER,
		tags JSONB
	);

	CREATE TABLE IF NOT EXISTS model_parameters (
		model_id TEXT PRIMARY KEY REFERENCES models(id) ON DELETE CASCADE,
		parameters JSONB NOT NULL,
		layer_sizes JSONB NOT NULL
	);

	CREATE TABLE IF NOT EXISTS training_metrics (
		id SERIAL PRIMARY KEY,
		model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
		epoch INTEGER,
		loss DOUBLE PRECISION,
		accuracy DOUBLE PRECISION,
		timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		metadata JSONB
	);

	CREATE INDEX IF NOT EXISTS idx_metrics_model ON training_metrics(model_id);
	CREATE INDEX IF NOT EXISTS idx_metrics_epoch ON training_metrics(model_id, epoch);
	CREATE INDEX IF NOT EXISTS idx_models_tags ON models USING GIN(tags);
	`

	_, err := s.db.Exec(schema)
	if err != nil {
		return fmt.Errorf("failed to create schema: %w", err)
	}

	return nil
}

// Close closes the database connection
func (s *PostgresStorage) Close() error {
	return s.db.Close()
}

// SaveModel saves a model snapshot to the database
func (s *PostgresStorage) SaveModel(snapshot *ModelSnapshot) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback()

	// Serialize tags
	tagsJSON, err := json.Marshal(snapshot.Metadata.Tags)
	if err != nil {
		return fmt.Errorf("failed to marshal tags: %w", err)
	}

	// Insert or update model metadata
	_, err = tx.Exec(`
		INSERT INTO models (id, name, description, architecture, parameter_count, tags, updated_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7)
		ON CONFLICT(id) DO UPDATE SET
			name = EXCLUDED.name,
			description = EXCLUDED.description,
			architecture = EXCLUDED.architecture,
			parameter_count = EXCLUDED.parameter_count,
			tags = EXCLUDED.tags,
			updated_at = EXCLUDED.updated_at
	`, snapshot.Metadata.ID, snapshot.Metadata.Name, snapshot.Metadata.Description,
		snapshot.Metadata.Architecture, len(snapshot.Parameters), tagsJSON, time.Now())

	if err != nil {
		return fmt.Errorf("failed to save model metadata: %w", err)
	}

	// Serialize parameters and layer sizes
	paramsJSON, err := json.Marshal(snapshot.Parameters)
	if err != nil {
		return fmt.Errorf("failed to marshal parameters: %w", err)
	}

	layerSizesJSON, err := json.Marshal(snapshot.LayerSizes)
	if err != nil {
		return fmt.Errorf("failed to marshal layer sizes: %w", err)
	}

	// Insert or update parameters
	_, err = tx.Exec(`
		INSERT INTO model_parameters (model_id, parameters, layer_sizes)
		VALUES ($1, $2, $3)
		ON CONFLICT(model_id) DO UPDATE SET
			parameters = EXCLUDED.parameters,
			layer_sizes = EXCLUDED.layer_sizes
	`, snapshot.Metadata.ID, paramsJSON, layerSizesJSON)

	if err != nil {
		return fmt.Errorf("failed to save parameters: %w", err)
	}

	return tx.Commit()
}

// LoadModel loads a model snapshot from the database
func (s *PostgresStorage) LoadModel(id string) (*ModelSnapshot, error) {
	// Load metadata
	var metadata ModelMetadata
	var tagsJSON []byte
	err := s.db.QueryRow(`
		SELECT id, name, description, architecture, created_at, updated_at, parameter_count, tags
		FROM models WHERE id = $1
	`, id).Scan(&metadata.ID, &metadata.Name, &metadata.Description, &metadata.Architecture,
		&metadata.CreatedAt, &metadata.UpdatedAt, &metadata.ParameterCount, &tagsJSON)

	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("model not found: %s", id)
		}
		return nil, fmt.Errorf("failed to load model metadata: %w", err)
	}

	// Deserialize tags
	if len(tagsJSON) > 0 {
		if err := json.Unmarshal(tagsJSON, &metadata.Tags); err != nil {
			return nil, fmt.Errorf("failed to unmarshal tags: %w", err)
		}
	}

	// Load parameters
	var paramsJSON, layerSizesJSON []byte
	err = s.db.QueryRow(`
		SELECT parameters, layer_sizes FROM model_parameters WHERE model_id = $1
	`, id).Scan(&paramsJSON, &layerSizesJSON)

	if err != nil {
		return nil, fmt.Errorf("failed to load parameters: %w", err)
	}

	var parameters []float64
	if err := json.Unmarshal(paramsJSON, &parameters); err != nil {
		return nil, fmt.Errorf("failed to unmarshal parameters: %w", err)
	}

	var layerSizes []int
	if err := json.Unmarshal(layerSizesJSON, &layerSizes); err != nil {
		return nil, fmt.Errorf("failed to unmarshal layer sizes: %w", err)
	}

	return &ModelSnapshot{
		Metadata:   &metadata,
		Parameters: parameters,
		LayerSizes: layerSizes,
	}, nil
}

// ListModels lists all saved models
func (s *PostgresStorage) ListModels() ([]*ModelMetadata, error) {
	rows, err := s.db.Query(`
		SELECT id, name, description, architecture, created_at, updated_at, parameter_count, tags
		FROM models ORDER BY updated_at DESC
	`)
	if err != nil {
		return nil, fmt.Errorf("failed to list models: %w", err)
	}
	defer rows.Close()

	var models []*ModelMetadata
	for rows.Next() {
		var metadata ModelMetadata
		var tagsJSON []byte
		err := rows.Scan(&metadata.ID, &metadata.Name, &metadata.Description, &metadata.Architecture,
			&metadata.CreatedAt, &metadata.UpdatedAt, &metadata.ParameterCount, &tagsJSON)
		if err != nil {
			return nil, fmt.Errorf("failed to scan model: %w", err)
		}

		if len(tagsJSON) > 0 {
			if err := json.Unmarshal(tagsJSON, &metadata.Tags); err != nil {
				return nil, fmt.Errorf("failed to unmarshal tags: %w", err)
			}
		}

		models = append(models, &metadata)
	}

	return models, rows.Err()
}

// SaveMetric saves a training metric
func (s *PostgresStorage) SaveMetric(metric *TrainingMetric) error {
	metadataJSON, err := json.Marshal(metric.Metadata)
	if err != nil {
		return fmt.Errorf("failed to marshal metadata: %w", err)
	}

	err = s.db.QueryRow(`
		INSERT INTO training_metrics (model_id, epoch, loss, accuracy, timestamp, metadata)
		VALUES ($1, $2, $3, $4, $5, $6)
		RETURNING id
	`, metric.ModelID, metric.Epoch, metric.Loss, metric.Accuracy, metric.Timestamp, metadataJSON).Scan(&metric.ID)

	if err != nil {
		return fmt.Errorf("failed to save metric: %w", err)
	}

	return nil
}

// GetMetrics retrieves all metrics for a specific model
func (s *PostgresStorage) GetMetrics(modelID string) ([]*TrainingMetric, error) {
	rows, err := s.db.Query(`
		SELECT id, model_id, epoch, loss, accuracy, timestamp, metadata
		FROM training_metrics WHERE model_id = $1 ORDER BY epoch
	`, modelID)
	if err != nil {
		return nil, fmt.Errorf("failed to get metrics: %w", err)
	}
	defer rows.Close()

	var metrics []*TrainingMetric
	for rows.Next() {
		var metric TrainingMetric
		var metadataJSON []byte
		err := rows.Scan(&metric.ID, &metric.ModelID, &metric.Epoch, &metric.Loss,
			&metric.Accuracy, &metric.Timestamp, &metadataJSON)
		if err != nil {
			return nil, fmt.Errorf("failed to scan metric: %w", err)
		}

		if len(metadataJSON) > 0 {
			if err := json.Unmarshal(metadataJSON, &metric.Metadata); err != nil {
				return nil, fmt.Errorf("failed to unmarshal metadata: %w", err)
			}
		}

		metrics = append(metrics, &metric)
	}

	return metrics, rows.Err()
}

// DeleteModel deletes a model and all its associated data
func (s *PostgresStorage) DeleteModel(id string) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback()

	// Delete metrics (cascades from foreign key, but explicit is clearer)
	_, err = tx.Exec("DELETE FROM training_metrics WHERE model_id = $1", id)
	if err != nil {
		return fmt.Errorf("failed to delete metrics: %w", err)
	}

	// Delete parameters
	_, err = tx.Exec("DELETE FROM model_parameters WHERE model_id = $1", id)
	if err != nil {
		return fmt.Errorf("failed to delete parameters: %w", err)
	}

	// Delete model
	_, err = tx.Exec("DELETE FROM models WHERE id = $1", id)
	if err != nil {
		return fmt.Errorf("failed to delete model: %w", err)
	}

	return tx.Commit()
}
