pipeline {
    agent any

    environment {
        KAGGLE_KERNEL = "asadkhan121121/pdc-a2-fa23-bcs-121-train"
        IMAGE_NAME    = "pdc-a2-food101-api"
        CONTAINER     = "pdc-a2-api"
        HOST_PORT     = "8000"
    }

    stages {
        stage('Checkout Code') {
            steps {
                checkout scm
            }
        }

        stage('Fetch Trained Artifacts from Kaggle') {
            steps {
                sh '''
                    set -e
                    STATUS=$(kaggle kernels status "$KAGGLE_KERNEL")
                    echo "$STATUS"
                    echo "$STATUS" | grep -q "COMPLETE" || {
                        echo "Kaggle kernel is not COMPLETE yet. Aborting build."
                        exit 1
                    }
                    rm -rf /tmp/kaggle_out && mkdir -p /tmp/kaggle_out
                    kaggle kernels output "$KAGGLE_KERNEL" -p /tmp/kaggle_out
                    cp -f /tmp/kaggle_out/model.pt app/model.pt
                    cp -f /tmp/kaggle_out/metrics.json app/metrics.json
                    ls -lh app/model.pt app/metrics.json
                    cat app/metrics.json
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                sh '''
                    set -e
                    docker build -t "${IMAGE_NAME}:${BUILD_NUMBER}" -t "${IMAGE_NAME}:latest" .
                '''
            }
        }

        stage('Deploy & Verify Container') {
            steps {
                sh '''
                    set -e
                    docker rm -f "${CONTAINER}" || true
                    docker run -d \
                        --name "${CONTAINER}" \
                        --restart unless-stopped \
                        -p "${HOST_PORT}:8000" \
                        "${IMAGE_NAME}:latest"

                    for i in $(seq 1 15); do
                        if curl -sf "http://localhost:${HOST_PORT}/accuracy" > /tmp/acc.json; then
                            echo "Container healthy! /accuracy response:"
                            cat /tmp/acc.json
                            exit 0
                        fi
                        sleep 2
                    done

                    echo "Health check failed. Container logs:"
                    docker logs "${CONTAINER}"
                    exit 1
                '''
            }
        }
    }

    post {
        always {
            sh 'docker image prune -f || true'
        }
    }
}
