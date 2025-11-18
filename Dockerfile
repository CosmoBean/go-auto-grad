# Build stage
FROM golang:1.23-alpine AS builder

# Install build dependencies
RUN apk add --no-cache git gcc musl-dev sqlite-dev

WORKDIR /app

# Copy go mod files
COPY go.mod go.sum ./

# Download dependencies
RUN go mod download

# Copy source code
COPY . .

# Build the application
RUN CGO_ENABLED=1 GOOS=linux go build -a -installsuffix cgo -o /app/examples/simple examples/simple.go
RUN CGO_ENABLED=1 GOOS=linux go build -a -installsuffix cgo -o /app/examples/neural_net examples/neural_net.go
RUN CGO_ENABLED=1 GOOS=linux go build -a -installsuffix cgo -o /app/examples/with_database examples/with_database.go

# Test stage
FROM golang:1.23-alpine AS test

# Install runtime dependencies
RUN apk add --no-cache git gcc musl-dev sqlite-dev postgresql-client

WORKDIR /app

# Copy go mod files
COPY go.mod go.sum ./
RUN go mod download

# Copy source code
COPY . .

# Default command runs tests
CMD ["go", "test", "./autograd", "./storage", "-v"]

# Runtime stage
FROM alpine:latest AS runtime

# Install runtime dependencies
RUN apk --no-cache add ca-certificates sqlite-libs libpq

WORKDIR /root/

# Copy built binaries from builder
COPY --from=builder /app/examples/simple ./simple
COPY --from=builder /app/examples/neural_net ./neural_net
COPY --from=builder /app/examples/with_database ./with_database

# Default command
CMD ["./simple"]
