import base64
import io
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from torchvision import transforms
from werkzeug.utils import secure_filename

# Import AdaIN code
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'static' / 'uploads'
EXAMPLES_DIR = BASE_DIR / 'examples'

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'templates'),
    static_folder=str(BASE_DIR / 'static'),
)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'change-me-in-production')
app.config['UPLOAD_FOLDER'] = str(UPLOAD_DIR)
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_ORIGINS = os.environ.get('ALLOWED_ORIGINS', '*')
MAX_IMAGE_SIZE = int(os.environ.get('MAX_IMAGE_SIZE', '512'))


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get('Origin')
    if ALLOWED_ORIGINS == '*':
        response.headers['Access-Control-Allow-Origin'] = '*'
    elif origin:
        allowed = [o.strip() for o in ALLOWED_ORIGINS.split(',') if o.strip()]
        if origin in allowed:
            response.headers['Access-Control-Allow-Origin'] = origin
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

VGG_PATH = Path(os.environ.get('VGG_PATH', str(BASE_DIR / 'vgg_normalised.pth')))
DECODER_PATH = Path(
    os.environ.get(
        'DECODER_PATH',
        str(BASE_DIR / 'experiment' / 'final_exp' / 'decoder_final.pth'),
    )
)

encoder = VGGEncoder(str(VGG_PATH), map_location=device).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(str(DECODER_PATH), map_location=device, weights_only=False))

encoder.eval()
decoder.eval()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def style_transfer(content_image, style_image, encoder, decoder, alpha, device, max_size=MAX_IMAGE_SIZE):
    transform = transforms.Compose([
        transforms.Resize(max_size),
        transforms.ToTensor(),
    ])
    content_tensor = transform(content_image).unsqueeze(0).to(device)
    style_tensor = transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_tensor, is_test=True)
        style_feats = encoder(style_tensor, is_test=True)
        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)
        stylized_feats = alpha * stylized_feats + (1.0 - alpha) * content_feats
        stylized_image = decoder(stylized_feats)

    return stylized_image


def tensor_to_pil(image_tensor):
    image = image_tensor.cpu().clone().squeeze(0).clamp(0, 1)
    return transforms.ToPILImage()(image)


def save_image(image, path):
    tensor_to_pil(image).save(path)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'device': str(device),
        'vgg_loaded': VGG_PATH.exists(),
        'decoder_loaded': DECODER_PATH.exists(),
    })


@app.route('/api/transfer', methods=['POST', 'OPTIONS'])
def api_transfer():
    if request.method == 'OPTIONS':
        return ('', 204)

    content_file = request.files.get('content')
    style_file = request.files.get('style')

    if not content_file or not content_file.filename:
        return jsonify({'error': 'Please upload a content image.'}), 400
    if not style_file or not style_file.filename:
        return jsonify({'error': 'Please upload a style image.'}), 400
    if not allowed_file(content_file.filename) or not allowed_file(style_file.filename):
        return jsonify({'error': 'Only PNG, JPG, and JPEG images are allowed.'}), 400

    try:
        alpha = float(request.form.get('alpha', 1.0))
        alpha = max(0.0, min(1.0, alpha))
    except ValueError:
        return jsonify({'error': 'Invalid alpha value.'}), 400

    try:
        content_image = Image.open(content_file.stream).convert('RGB')
        style_image = Image.open(style_file.stream).convert('RGB')

        stylized_tensor = style_transfer(content_image, style_image, encoder, decoder, alpha, device)
        result_pil = tensor_to_pil(stylized_tensor)

        buf = io.BytesIO()
        result_pil.save(buf, format='JPEG', quality=92)
        buf.seek(0)
        encoded = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({
            'image': f'data:image/jpeg;base64,{encoded}',
            'alpha': alpha,
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/', methods=['GET', 'POST'])
def index():
    result_image = None
    content_filename = None
    style_filename = None
    alpha = 1.0
    error = None

    if request.method == 'POST':
        content_file = request.files.get('content')
        style_file = request.files.get('style')

        if content_file and content_file.filename:
            if allowed_file(content_file.filename):
                content_filename = secure_filename(content_file.filename)
                content_file.save(str(UPLOAD_DIR / content_filename))
            else:
                error = 'Content image must be PNG, JPG, or JPEG.'
        else:
            content_filename = secure_filename(request.form.get('content_path', '')) or None

        if style_file and style_file.filename:
            if allowed_file(style_file.filename):
                style_filename = secure_filename(style_file.filename)
                style_file.save(str(UPLOAD_DIR / style_filename))
            else:
                error = 'Style image must be PNG, JPG, or JPEG.'
        else:
            style_filename = secure_filename(request.form.get('style_path', '')) or None

        try:
            alpha = max(0.0, min(1.0, float(request.form.get('alpha', 1.0))))
        except ValueError:
            alpha = 1.0

        if not error:
            if not content_filename:
                error = 'Please upload content image'
            elif not style_filename:
                error = 'Please upload style image'
            else:
                content_path = UPLOAD_DIR / content_filename
                style_path = UPLOAD_DIR / style_filename
                try:
                    content_image = Image.open(content_path).convert('RGB')
                    style_image = Image.open(style_path).convert('RGB')

                    stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha, device)

                    result_filename = f'stylized_{content_filename}'
                    result_path = UPLOAD_DIR / result_filename
                    save_image(stylized_image, str(result_path))
                    result_image = result_filename
                except Exception as exc:
                    error = str(exc)

    return render_template(
        'index.html',
        result_image=result_image,
        content_image=content_filename,
        style_image=style_filename,
        alpha=alpha,
        error=error,
    )


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(str(EXAMPLES_DIR), filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    debug = os.environ.get('FLASK_DEBUG', '1') == '1'
    app.run(host='0.0.0.0', port=port, debug=debug)
