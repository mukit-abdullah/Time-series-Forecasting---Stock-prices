"""
Simple Web Interface for Stock Forecasting
Creates a basic HTML interface when Gradio is not available
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.parse
from gradio_app import SimpleStockForecaster
import base64
import io

class StockForecastHandler(BaseHTTPRequestHandler):
    """HTTP request handler for stock forecasting"""
    
    def __init__(self, *args, **kwargs):
        self.forecaster = SimpleStockForecaster()
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        """Handle GET requests"""
        if self.path == '/' or self.path == '/index.html':
            self.serve_main_page()
        elif self.path.startswith('/forecast'):
            self.handle_forecast_request()
        else:
            self.send_error(404)
    
    def serve_main_page(self):
        """Serve the main HTML page"""
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>📈 Stock Price Forecasting Dashboard</title>
            <style>
                body {
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                    background-color: #f5f5f5;
                }
                .header {
                    text-align: center;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 30px;
                    border-radius: 10px;
                    margin-bottom: 30px;
                }
                .container {
                    background: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                }
                .form-group {
                    margin-bottom: 20px;
                }
                label {
                    display: block;
                    margin-bottom: 5px;
                    font-weight: bold;
                    color: #333;
                }
                select, input {
                    width: 100%;
                    padding: 10px;
                    border: 2px solid #ddd;
                    border-radius: 5px;
                    font-size: 16px;
                }
                button {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 12px 30px;
                    border: none;
                    border-radius: 5px;
                    font-size: 16px;
                    cursor: pointer;
                    width: 100%;
                }
                button:hover {
                    opacity: 0.9;
                }
                .results {
                    margin-top: 30px;
                    padding: 20px;
                    background: #f8f9fa;
                    border-radius: 5px;
                    display: none;
                }
                .loading {
                    text-align: center;
                    padding: 20px;
                    display: none;
                }
                .error {
                    color: #dc3545;
                    background: #f8d7da;
                    padding: 10px;
                    border-radius: 5px;
                    margin: 10px 0;
                }
                .success {
                    color: #155724;
                    background: #d4edda;
                    padding: 10px;
                    border-radius: 5px;
                    margin: 10px 0;
                }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    margin-top: 20px;
                }
                th, td {
                    padding: 10px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }
                th {
                    background-color: #f8f9fa;
                    font-weight: bold;
                }
                .plot-container {
                    text-align: center;
                    margin: 20px 0;
                }
                .plot-container img {
                    max-width: 100%;
                    border-radius: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📈 Stock Price Forecasting Dashboard</h1>
                <p>Generate stock price forecasts using ARIMA, LSTM, or Prophet models</p>
            </div>
            
            <div class="container">
                <form id="forecastForm">
                    <div class="form-group">
                        <label for="stock">Select Stock:</label>
                        <select id="stock" name="stock">
                            <option value="Apple">Apple (AAPL)</option>
                            <option value="S&P 500">S&P 500 (^GSPC)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="model">Select Model:</label>
                        <select id="model" name="model">
                            <option value="ARIMA">ARIMA (Statistical)</option>
                            <option value="Prophet">Prophet (Facebook)</option>
                            <option value="LSTM">LSTM (Neural Network)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="horizon">Forecast Horizon (days):</label>
                        <input type="range" id="horizon" name="horizon" min="5" max="60" value="20" 
                               oninput="document.getElementById('horizonValue').textContent = this.value">
                        <span>Days: <strong id="horizonValue">20</strong></span>
                    </div>
                    
                    <button type="submit">Generate Forecast 🚀</button>
                </form>
                
                <div class="loading" id="loading">
                    <h3>🔄 Generating forecast...</h3>
                    <p>This may take a few moments depending on the selected model.</p>
                </div>
                
                <div class="results" id="results">
                    <div id="summary"></div>
                    <div id="plot" class="plot-container"></div>
                    <div id="table"></div>
                </div>
            </div>
            
            <script>
                document.getElementById('forecastForm').addEventListener('submit', function(e) {
                    e.preventDefault();
                    
                    const formData = new FormData(this);
                    const params = new URLSearchParams();
                    
                    for (let [key, value] of formData.entries()) {
                        params.append(key, value);
                    }
                    
                    // Show loading
                    document.getElementById('loading').style.display = 'block';
                    document.getElementById('results').style.display = 'none';
                    
                    // Make request
                    fetch('/forecast?' + params.toString())
                        .then(response => response.json())
                        .then(data => {
                            document.getElementById('loading').style.display = 'none';
                            
                            if (data.error) {
                                document.getElementById('results').innerHTML = 
                                    '<div class="error">Error: ' + data.error + '</div>';
                            } else {
                                displayResults(data);
                            }
                            
                            document.getElementById('results').style.display = 'block';
                        })
                        .catch(error => {
                            document.getElementById('loading').style.display = 'none';
                            document.getElementById('results').innerHTML = 
                                '<div class="error">Network error: ' + error.message + '</div>';
                            document.getElementById('results').style.display = 'block';
                        });
                });
                
                function displayResults(data) {
                    // Display summary
                    document.getElementById('summary').innerHTML = 
                        '<div class="success">' + data.summary.replace(/\\n/g, '<br>') + '</div>';
                    
                    // Display plot
                    if (data.plot) {
                        document.getElementById('plot').innerHTML = 
                            '<img src="data:image/png;base64,' + data.plot + '" alt="Forecast Plot">';
                    }
                    
                    // Display table
                    if (data.forecast_data && data.forecast_data.length > 0) {
                        let tableHtml = '<h3>📅 Forecast Table</h3><table><thead><tr>';
                        
                        // Headers
                        Object.keys(data.forecast_data[0]).forEach(key => {
                            tableHtml += '<th>' + key + '</th>';
                        });
                        tableHtml += '</tr></thead><tbody>';
                        
                        // Rows (show first 10)
                        data.forecast_data.slice(0, 10).forEach(row => {
                            tableHtml += '<tr>';
                            Object.values(row).forEach(value => {
                                if (typeof value === 'number') {
                                    tableHtml += '<td>' + value.toFixed(2) + '</td>';
                                } else {
                                    tableHtml += '<td>' + value + '</td>';
                                }
                            });
                            tableHtml += '</tr>';
                        });
                        
                        tableHtml += '</tbody></table>';
                        document.getElementById('table').innerHTML = tableHtml;
                    }
                }
            </script>
        </body>
        </html>
        """
        
        self.send_response(200)
        self.send_header('Content-type', 'text/html')
        self.end_headers()
        self.wfile.write(html_content.encode())
    
    def handle_forecast_request(self):
        """Handle forecast API request"""
        try:
            # Parse query parameters
            query = urllib.parse.urlparse(self.path).query
            params = urllib.parse.parse_qs(query)
            
            stock_name = params.get('stock', ['Apple'])[0]
            model_name = params.get('model', ['ARIMA'])[0]
            forecast_horizon = int(params.get('horizon', ['20'])[0])
            
            # Generate forecast
            forecaster = SimpleStockForecaster()
            summary, forecast_df, plot_b64 = forecaster.generate_forecast(
                stock_name, model_name, forecast_horizon
            )
            
            # Prepare response
            if forecast_df is not None and not forecast_df.empty:
                # Convert DataFrame to list of dictionaries
                forecast_data = forecast_df.to_dict('records')
                
                # Format dates as strings
                for row in forecast_data:
                    if 'Date' in row:
                        row['Date'] = row['Date'].strftime('%Y-%m-%d')
                
                response_data = {
                    'success': True,
                    'summary': summary,
                    'forecast_data': forecast_data,
                    'plot': plot_b64
                }
            else:
                response_data = {
                    'success': False,
                    'error': summary
                }
            
            # Send JSON response
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode())
            
        except Exception as e:
            # Send error response
            error_response = {
                'success': False,
                'error': str(e)
            }
            
            self.send_response(500)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(error_response).encode())

def run_server(port=8080):
    """Run the web server"""
    server_address = ('', port)
    httpd = HTTPServer(server_address, StockForecastHandler)
    
    print(f"🌐 Starting Stock Forecasting Web Server...")
    print(f"📍 Server running at: http://localhost:{port}")
    print(f"🔗 Open your browser and navigate to the URL above")
    print(f"⏹️  Press Ctrl+C to stop the server")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print(f"\n🛑 Server stopped by user")
        httpd.server_close()

if __name__ == "__main__":
    run_server()
