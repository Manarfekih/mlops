
 // Jenkinsfile: the pipeline is described in a versioned file
pipeline {
    // Run on any available Jenkins agent
    agent any

    options {
        timestamps() // Timestamp each log line
        disableConcurrentBuilds() // Never run two builds simultaneously
    }

    stages {
        stage('Install') {
            steps {
                // Create a Python virtual environment
                sh 'python3 -m venv venv'

                // Install project dependencies
                sh 'venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }

        stage('Train') {
            steps {
                sh 'venv/bin/python train_ci.py'
            }
        }

        stage('Tests') {
            steps {
                // Generate a test report readable by Jenkins
                sh 'venv/bin/pytest test_ci.py -v --junitxml=report.xml'
            }

            post {
                // Publish the report even if a test fails
                always {
                    junit 'report.xml'
                }
            }
        }

        stage('Docker image') {
            steps {
                // BUILD_NUMBER is provided automatically by Jenkins
                sh 'docker build -t churn-api:$BUILD_NUMBER .'
            }
        }

        stage('Publish to GHCR') {
            // This stage runs only on the develop branch
            when {
                branch 'develop'
            }

            steps {
                // Inject the GitHub credentials securely
                withCredentials([usernamePassword(
                    credentialsId: 'github-pat',
                    usernameVariable: 'GH_USER',
                    passwordVariable: 'GH_TOKEN'
                )]) {
                    sh '''
                        echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin

                        IMAGE=ghcr.io/$(echo "$GH_USER" | tr A-Z a-z)/churn-api:jenkins-$BUILD_NUMBER

                        docker tag churn-api:$BUILD_NUMBER $IMAGE
                        docker push $IMAGE
                    '''
                }
            }

            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        success {
            echo "Pipeline completed successfully"
        }

        failure {
            echo "Pipeline failed: open the log of the red stage"
        }
    }
}
