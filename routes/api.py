from flask import Blueprint, jsonify

api_bp = Blueprint('api', __name__)

@api_bp.route('/test', methods=['GET'])
def test():
    return jsonify({'message': 'Flask is working!'})

@api_bp.route('/upload', methods=['POST'])
def upload_file():
    # We'll add file upload logic here
    return jsonify({'status': 'File upload endpoint ready'})