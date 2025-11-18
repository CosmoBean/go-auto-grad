.PHONY: help test test-unit test-integration test-all clean build run docker-up docker-down docker-test fmt vet lint

# Default target
.DEFAULT_GOAL := help

## help: Display this help message
help:
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*##"; printf "\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

## test: Run all tests
test: test-unit

## test-unit: Run unit tests (SQLite only)
test-unit:
	@echo "Running unit tests..."
	go test ./autograd ./storage -v -race -coverprofile=coverage.out

## test-integration: Run integration tests with PostgreSQL (requires Docker)
test-integration: docker-up
	@echo "Waiting for PostgreSQL to be ready..."
	@sleep 5
	@echo "Running integration tests with PostgreSQL..."
	POSTGRES_HOST=localhost \
	POSTGRES_PORT=5432 \
	POSTGRES_USER=autograd \
	POSTGRES_PASSWORD=autograd_secret \
	POSTGRES_DB=autograd_test \
	POSTGRES_SSLMODE=disable \
	go test ./storage -v -run TestPostgres
	@$(MAKE) docker-down

## test-all: Run all tests including integration tests
test-all: test-unit test-integration

## test-coverage: Run tests with coverage report
test-coverage:
	@echo "Running tests with coverage..."
	go test ./autograd ./storage -coverprofile=coverage.out
	go tool cover -html=coverage.out -o coverage.html
	@echo "Coverage report generated: coverage.html"

## clean: Clean build artifacts and test files
clean:
	@echo "Cleaning..."
	rm -f coverage.out coverage.html
	rm -f *.db
	rm -f examples/simple examples/neural_net examples/with_database
	docker-compose down -v 2>/dev/null || true

## build: Build all examples
build:
	@echo "Building examples..."
	go build -o examples/simple examples/simple.go
	go build -o examples/neural_net examples/neural_net.go
	go build -o examples/with_database examples/with_database.go

## run-simple: Run simple example
run-simple:
	go run examples/simple.go

## run-neural: Run neural network example
run-neural:
	go run examples/neural_net.go

## run-database: Run database integration example
run-database:
	go run examples/with_database.go

## docker-up: Start Docker services (PostgreSQL)
docker-up:
	@echo "Starting Docker services..."
	docker-compose up -d postgres

## docker-down: Stop Docker services
docker-down:
	@echo "Stopping Docker services..."
	docker-compose down

## docker-test: Run tests in Docker container
docker-test:
	@echo "Running tests in Docker..."
	docker-compose run --rm test

## docker-build: Build Docker image
docker-build:
	@echo "Building Docker image..."
	docker build -t go-autograd:latest .

## docker-pgadmin: Start PgAdmin (database management tool)
docker-pgadmin:
	@echo "Starting PgAdmin..."
	docker-compose --profile tools up -d pgadmin
	@echo "PgAdmin available at http://localhost:5050"
	@echo "Email: admin@autograd.com"
	@echo "Password: admin"

## fmt: Format code
fmt:
	@echo "Formatting code..."
	gofmt -s -w .

## vet: Run go vet
vet:
	@echo "Running go vet..."
	go vet ./autograd ./storage

## lint: Run linter (requires golangci-lint)
lint:
	@echo "Running linter..."
	golangci-lint run

## deps: Download dependencies
deps:
	@echo "Downloading dependencies..."
	go mod download
	go mod verify

## tidy: Tidy go.mod
tidy:
	@echo "Tidying go.mod..."
	go mod tidy
