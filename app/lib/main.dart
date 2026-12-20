import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() => runApp(const LeafApp());

class LeafApp extends StatelessWidget {
  const LeafApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Penyakit Daun Kentang',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.green, useMaterial3: true),
      home: const HomePage(),
    );
  }
}

// Ukuran input model (sama dengan saat training).
const int kSize = 224;

// Hanya varian float16 (sama dengan jurnal dan API).
// Kunci = nama model di API (?model=...), nilai = nama file di assets/models/.
const Map<String, String> kModels = {
  'mobilenetv2': 'mobilenetv2_float16.tflite',
  'efficientnetb0': 'efficientnetb0_float16.tflite',
};

// Di emulator Android, 10.0.2.2 adalah alamat laptop (host).
const String kApiUrl = 'http://10.0.2.2:8000';

// Penolakan gambar yang bukan daun kentang.
const double kMinConfidence = 0.80; // di bawah ini dianggap tidak dikenali
const double kMinGreenRatio = 0.20; // minimal 20% piksel kehijauan

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final ImagePicker _picker = ImagePicker();

  List<String> _labels = [];
  Interpreter? _interpreter;
  String _model = 'mobilenetv2';
  bool _useApi = true; // sakelar API lokal
  bool _dariApi = false; // true bila hasil terakhir dari API
  String? _ditolak; // alasan gambar ditolak (bukan daun kentang)
  String? _source; // asal hasil: API atau di HP

  File? _file;
  List? _input; // hasil preprocessing, bentuk [1, 224, 224, 3]
  List<double>? _probs;
  double? _ms; // waktu satu kali inferensi (ms)
  String? _bench;
  String? _error;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _init();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _init() async {
    try {
      final raw = await DefaultAssetBundle.of(context).loadString('assets/labels.txt');
      _labels = raw.split('\n').map((e) => e.trim()).where((e) => e.isNotEmpty).toList();
      await _loadModel(_model);
    } catch (e) {
      setState(() => _error = 'Gagal memuat label atau model: $e');
    }
  }

  Future<void> _loadModel(String name) async {
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      _interpreter?.close();
      _interpreter = null;
      _model = name;
      _bench = null;
      _probs = null;
      _ditolak = null;
      _interpreter = await Interpreter.fromAsset('assets/models/${kModels[name]}');
      if (_input != null) await _predict();
    } catch (e) {
      _error = 'Gagal memuat model $name: $e';
    }
    setState(() => _busy = false);
  }

  Future<void> _pick(ImageSource source) async {
    try {
      final x = await _picker.pickImage(source: source, maxWidth: 1280, maxHeight: 1280);
      if (x == null) return;
      setState(() {
        _busy = true;
        _error = null;
        _bench = null;
        _probs = null;
        _ditolak = null;
      });
      final bytes = await File(x.path).readAsBytes();
      _input = _preprocess(bytes);
      _file = File(x.path);
      await _predict();
    } catch (e) {
      _error = 'Gagal memproses gambar: $e';
    }
    setState(() => _busy = false);
  }

  // Preprocessing HARUS sama dengan Python: RGB, 224x224, float32, nilai piksel 0-255
  // (normalisasi sudah ada di dalam model). Gambar dipotong persegi di tengah
  // lalu diperkecil.
  List _preprocess(Uint8List bytes) {
    var image = img.decodeImage(bytes);
    if (image == null) throw Exception('Gambar tidak dapat dibaca');
    image = img.bakeOrientation(image);
    if (image.numChannels < 3) image = image.convert(numChannels: 3);
    final side = math.min(image.width, image.height);
    image = img.copyCrop(
      image,
      x: (image.width - side) ~/ 2,
      y: (image.height - side) ~/ 2,
      width: side,
      height: side,
    );
    image = img.copyResize(
      image,
      width: kSize,
      height: kSize,
      interpolation: img.Interpolation.linear,
    );
    return [
      List.generate(kSize, (y) {
        return List.generate(kSize, (x) {
          final p = image!.getPixel(x, y);
          return [p.r.toDouble(), p.g.toDouble(), p.b.toDouble()];
        });
      }),
    ];
  }

  List<double> _inferOnce() {
    final out = [List<double>.filled(_labels.length, 0.0)];
    _interpreter!.run(_input!, out);
    return out[0];
  }

  // Proporsi piksel kehijauan pada gambar yang sudah diperkecil.
  double _greenRatio() {
    final rows = _input![0] as List;
    var green = 0;
    for (final row in rows) {
      for (final p in row as List) {
        final r = p[0] as double, g = p[1] as double, b = p[2] as double;
        if (g > 40 && g > r * 1.02 && g > b * 1.10) green++;
      }
    }
    return green / (kSize * kSize);
  }

  // Tolak gambar yang jelas bukan daun, lalu coba API (bila aktif).
  // Kalau API gagal, pakai model di HP.
  Future<void> _predict() async {
    if (_file == null || _input == null) return;
    _ditolak = null;
    if (_greenRatio() < kMinGreenRatio) {
      _probs = null;
      _ditolak = 'Gambar ini tidak terdeteksi sebagai daun kentang. '
          'Foto satu daun kentang dengan jelas.';
      return;
    }
    String? alasan;
    if (_useApi) {
      try {
        await _runApi();
        _cekKeyakinan();
        return;
      } catch (e) {
        alasan = '$e';
      }
    }
    _runLocal(alasan);
    _cekKeyakinan();
  }

  // Keyakinan rendah = kemungkinan besar bukan daun yang dikenali model.
  void _cekKeyakinan() {
    final p = _probs;
    if (p == null) return;
    final top = p.reduce(math.max);
    if (top < kMinConfidence) {
      _probs = null;
      _ditolak = 'Model tidak cukup yakin (${(top * 100).toStringAsFixed(1)}%). '
          'Kemungkinan ini bukan daun kentang yang dikenali. Coba foto lain.';
    }
  }

  Future<void> _runApi() async {
    final uri = Uri.parse('$kApiUrl/v1/predict?model=$_model');
    final request = http.MultipartRequest('POST', uri)
      ..files.add(await http.MultipartFile.fromPath('file', _file!.path));
    final sw = Stopwatch()..start();
    final response = await request
        .send()
        .then(http.Response.fromStream)
        .timeout(const Duration(seconds: 5));
    sw.stop();
    if (response.statusCode != 200) {
      throw Exception('API membalas status ${response.statusCode}');
    }
    final data = jsonDecode(response.body) as Map<String, dynamic>;
    final map = data['probabilities'] as Map<String, dynamic>;
    _probs = _labels.map((l) => (map[l] as num).toDouble()).toList();
    _ms = (data['inference_ms'] as num).toDouble();
    _dariApi = true;
    _source = 'API lokal (total kirim-terima ${sw.elapsedMilliseconds} ms)';
  }

  void _runLocal(String? alasan) {
    if (_interpreter == null || _input == null) return;
    final sw = Stopwatch()..start();
    final probs = _inferOnce();
    sw.stop();
    _probs = probs;
    _dariApi = false;
    _ms = sw.elapsedMicroseconds / 1000.0;
    _source = alasan == null ? 'Model di HP' : 'Model di HP (API gagal: $alasan)';
  }

   // Ukur waktu inferensi: 5 kali pemanasan, lalu 50 kali pengukuran.
  Future<void> _benchmark() async {
    if (_interpreter == null || _input == null) return;
    setState(() {
      _busy = true;
      _bench = null;
    });
    await Future.delayed(const Duration(milliseconds: 100));
    for (var i = 0; i < 5; i++) {
      _inferOnce();
    }
    final times = <double>[];
    for (var i = 0; i < 50; i++) {
      final sw = Stopwatch()..start();
      _inferOnce();
      sw.stop();
      times.add(sw.elapsedMicroseconds / 1000.0);
    }
    final mean = times.reduce((a, b) => a + b) / times.length;
    final variance = times
            .map((t) => (t - mean) * (t - mean))
            .reduce((a, b) => a + b) /
        (times.length - 1);
    final sd = math.sqrt(variance);
    times.sort();
    final median = (times[24] + times[25]) / 2;
    setState(() {
      _bench = 'Rata-rata ${mean.toStringAsFixed(2)} ms, SD ${sd.toStringAsFixed(2)} ms, '
          'median ${median.toStringAsFixed(2)} ms, '
          'min ${times.first.toStringAsFixed(2)} ms, maks ${times.last.toStringAsFixed(2)} ms '
          '(50 kali, setelah 5 kali pemanasan)';
      _busy = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final probs = _probs;
    int best = 0;
    if (probs != null) {
      for (var i = 1; i < probs.length; i++) {
        if (probs[i] > probs[best]) best = i;
      }
    }

    return Scaffold(
      appBar: AppBar(title: const Text('Deteksi Penyakit Daun Kentang')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            const Text('Model', style: TextStyle(fontWeight: FontWeight.bold)),
            DropdownButton<String>(
              isExpanded: true,
              value: _model,
              items: kModels.entries
                  .map((m) => DropdownMenuItem(value: m.key, child: Text(m.value)))
                  .toList(),
              onChanged: _busy ? null : (v) => _loadModel(v!),
            ),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Pakai API lokal'),
              subtitle: const Text('Jika tidak terjangkau, otomatis pakai model di HP'),
              value: _useApi,
              onChanged: _busy
                  ? null
                  : (v) async {
                      setState(() {
                        _useApi = v;
                        _busy = true;
                      });
                      await _predict();
                      setState(() => _busy = false);
                    },
            ),
            const SizedBox(height: 12),
            Container(
              height: 260,
              decoration: BoxDecoration(
                color: Colors.black12,
                borderRadius: BorderRadius.circular(12),
              ),
              clipBehavior: Clip.antiAlias,
              child: _file == null
                  ? const Center(child: Text('Belum ada gambar'))
                  : Image.file(_file!, fit: BoxFit.contain),
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _busy ? null : () => _pick(ImageSource.camera),
                    icon: const Icon(Icons.photo_camera),
                    label: const Text('Kamera'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.tonalIcon(
                    onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Galeri'),
                  ),
                ),
              ],
            ),
            if (_busy) const Padding(
              padding: EdgeInsets.only(top: 12),
              child: LinearProgressIndicator(),
            ),
            if (_error != null)
              Padding(
                padding: const EdgeInsets.only(top: 12),
                child: Text(_error!, style: const TextStyle(color: Colors.red)),
              ),
            if (_ditolak != null)
              Padding(
                padding: const EdgeInsets.only(top: 16),
                child: Card(
                  color: Theme.of(context).colorScheme.errorContainer,
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Text(_ditolak!),
                  ),
                ),
              ),
            if (probs != null) ...[
              const SizedBox(height: 16),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        _labels[best],
                        style: Theme.of(context).textTheme.headlineSmall,
                      ),
                      Text('Keyakinan ${(probs[best] * 100).toStringAsFixed(1)}%'),
                      if (!_dariApi)
                        Text('Waktu inferensi ${_ms!.toStringAsFixed(2)} ms (satu kali)'),
                      Text('Sumber: $_source'),
                      const SizedBox(height: 12),
                      for (var i = 0; i < probs.length; i++) ...[
                        Text('${_labels[i]}: ${(probs[i] * 100).toStringAsFixed(1)}%'),
                        LinearProgressIndicator(value: probs[i].clamp(0.0, 1.0)),
                        const SizedBox(height: 8),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 8),
              OutlinedButton.icon(
                onPressed: _busy ? null : _benchmark,
                icon: const Icon(Icons.speed),
                label: const Text('Ukur waktu inferensi di HP (50 kali)'),
              ),
              if (_bench != null)
                Padding(
                  padding: const EdgeInsets.only(top: 8),
                  child: Text(_bench!),
                ),
            ],
          ],
        ),
      ),
    );
  }
}