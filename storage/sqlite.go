package storage

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	_ "github.com/mattn/go-sqlite3"
)

// SQLiteStorage implements ModelStorage using SQLite
type SQLiteStorage struct {
	db       *sql.DB
	filePath string
}

// NewSQLiteStorage creates a new SQLite storage instance
func NewSQLiteStorage(filePath string) (*SQLiteStorage, error) {
	db, err := sql.Open("sqlite3", filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to open database: %w", err)
	}

	storage := &SQLiteStorage{
		db:       db,
		filePath: filePath,
	}

	return storage, nil
}

// Initialize creates the necessary tables
func (s *SQLiteStorage) Initialize() error {
	schema := `
	CREATE TABLE IF NOT EXISTS models (
		id TEXT PRIMARY KEY,
		name TEXT NOT NULL,
		description TEXT,
		architecture TEXT,
		created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		parameter_count INTEGER,
		tags TEXT
	);

	CREATE TABLE IF NOT EXISTS model_parameters (
		model_id TEXT PRIMARY KEY,
		parameters BLOB NOT NULL,
		layer_sizes TEXT NOT NULL,
		FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
	);

	CREATE TABLE IF NOT EXISTS training_metrics (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		model_id TEXT NOT NULL,
		epoch INTEGER,
		loss REAL,
		accuracy REAL,
		timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
		metadata TEXT,
		FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
	);

	CREATE INDEX IF NOT EXISTS idx_metrics_model ON training_metrics(model_id);
	CREATE INDEX IF NOT EXISTS idx_metrics_epoch ON training_metrics(model_id, epoch);
	`

	_, err := s.db.Exec(schema)
	if err != nil {
		return fmt.Errorf("failed to create schema: %w", err)
	}

	return nil
}

// Close closes the database connection
func (s *SQLiteStorage) Close() error {
	return s.db.Close()
}

// SaveModel saves a model snapshot to the database
func (s *SQLiteStorage) SaveModel(snapshot *ModelSnapshot) error {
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
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			name = excluded.name,
			description = excluded.description,
			architecture = excluded.architecture,
			parameter_count = excluded.parameter_count,
			tags = excluded.tags,
			updated_at = excluded.updated_at
	`, snapshot.Metadata.ID, snapshot.Metadata.Name, snapshot.Metadata.Description,
		snapshot.Metadata.Architecture, len(snapshot.Parameters), string(tagsJSON), time.Now())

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
		VALUES (?, ?, ?)
		ON CONFLICT(model_id) DO UPDATE SET
			parameters = excluded.parameters,
			layer_sizes = excluded.layer_sizes
	`, snapshot.Metadata.ID, paramsJSON, layerSizesJSON)

	if err != nil {
		return fmt.Errorf("failed to save parameters: %w", err)
	}

	return tx.Commit()
}

// LoadModel loads a model snapshot from the database
func (s *SQLiteStorage) LoadModel(id string) (*ModelSnapshot, error) {
	// Load metadata
	var metadata ModelMetadata
	var tagsJSON string
	err := s.db.QueryRow(`
		SELECT id, name, description, architecture, created_at, updated_at, parameter_count, tags
		FROM models WHERE id = ?
	`, id).Scan(&metadata.ID, &metadata.Name, &metadata.Description, &metadata.Architecture,
		&metadata.CreatedAt, &metadata.UpdatedAt, &metadata.ParameterCount, &tagsJSON)

	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("model not found: %s", id)
		}
		return nil, fmt.Errorf("failed to load model metadata: %w", err)
	}

	// Deserialize tags
	if tagsJSON != "" {
		if err := json.Unmarshal([]byte(tagsJSON), &metadata.Tags); err != nil {
			return nil, fmt.Errorf("failed to unmarshal tags: %w", err)
		}
	}

	// Load parameters
	var paramsJSON, layerSizesJSON string
	err = s.db.QueryRow(`
		SELECT parameters, layer_sizes FROM model_parameters WHERE model_id = ?
	`, id).Scan(&paramsJSON, &layerSizesJSON)

	if err != nil {
		return nil, fmt.Errorf("failed to load parameters: %w", err)
	}

	var parameters []float64
	if err := json.Unmarshal([]byte(paramsJSON), &parameters); err != nil {
		return nil, fmt.Errorf("failed to unmarshal parameters: %w", err)
	}

	var layerSizes []int
	if err := json.Unmarshal([]byte(layerSizesJSON), &layerSizes); err != nil {
		return nil, fmt.Errorf("failed to unmarshal layer sizes: %w", err)
	}

	return &ModelSnapshot{
		Metadata:   &metadata,
		Parameters: parameters,
		LayerSizes: layerSizes,
	}, nil
}

// ListModels lists all saved models
func (s *SQLiteStorage) ListModels() ([]*ModelMetadata, error) {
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
		var tagsJSON string
		err := rows.Scan(&metadata.ID, &metadata.Name, &metadata.Description, &metadata.Architecture,
			&metadata.CreatedAt, &metadata.UpdatedAt, &metadata.ParameterCount, &tagsJSON)
		if err != nil {
			return nil, fmt.Errorf("failed to scan model: %w", err)
		}

		if tagsJSON != "" {
			if err := json.Unmarshal([]byte(tagsJSON), &metadata.Tags); err != nil {
				return nil, fmt.Errorf("failed to unmarshal tags: %w", err)
			}
		}

		models = append(models, &metadata)
	}

	return models, rows.Err()
}

// SaveMetric saves a training metric
func (s *SQLiteStorage) SaveMetric(metric *TrainingMetric) error {
	metadataJSON, err := json.Marshal(metric.Metadata)
	if err != nil {
		return fmt.Errorf("failed to marshal metadata: %w", err)
	}

	result, err := s.db.Exec(`
		INSERT INTO training_metrics (model_id, epoch, loss, accuracy, timestamp, metadata)
		VALUES (?, ?, ?, ?, ?, ?)
	`, metric.ModelID, metric.Epoch, metric.Loss, metric.Accuracy, metric.Timestamp, string(metadataJSON))

	if err != nil {
		return fmt.Errorf("failed to save metric: %w", err)
	}

	id, err := result.LastInsertId()
	if err == nil {
		metric.ID = id
	}

	return nil
}

// GetMetrics retrieves all metrics for a specific model
func (s *SQLiteStorage) GetMetrics(modelID string) ([]*TrainingMetric, error) {
	rows, err := s.db.Query(`
		SELECT id, model_id, epoch, loss, accuracy, timestamp, metadata
		FROM training_metrics WHERE model_id = ? ORDER BY epoch
	`, modelID)
	if err != nil {
		return nil, fmt.Errorf("failed to get metrics: %w", err)
	}
	defer rows.Close()

	var metrics []*TrainingMetric
	for rows.Next() {
		var metric TrainingMetric
		var metadataJSON string
		err := rows.Scan(&metric.ID, &metric.ModelID, &metric.Epoch, &metric.Loss,
			&metric.Accuracy, &metric.Timestamp, &metadataJSON)
		if err != nil {
			return nil, fmt.Errorf("failed to scan metric: %w", err)
		}

		if metadataJSON != "" {
			if err := json.Unmarshal([]byte(metadataJSON), &metric.Metadata); err != nil {
				return nil, fmt.Errorf("failed to unmarshal metadata: %w", err)
			}
		}

		metrics = append(metrics, &metric)
	}

	return metrics, rows.Err()
}

// DeleteModel deletes a model and all its associated data
func (s *SQLiteStorage) DeleteModel(id string) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback()

	// Delete metrics
	_, err = tx.Exec("DELETE FROM training_metrics WHERE model_id = ?", id)
	if err != nil {
		return fmt.Errorf("failed to delete metrics: %w", err)
	}

	// Delete parameters
	_, err = tx.Exec("DELETE FROM model_parameters WHERE model_id = ?", id)
	if err != nil {
		return fmt.Errorf("failed to delete parameters: %w", err)
	}

	// Delete model
	_, err = tx.Exec("DELETE FROM models WHERE id = ?", id)
	if err != nil {
		return fmt.Errorf("failed to delete model: %w", err)
	}

	return tx.Commit()
}
