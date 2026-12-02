"""Run with: python my_project.py results/run-1
for the run in my workshop ill use results/run-2



dont forget venv stuff

python3 -m venv .venv
source .venv/bin/activate
python -m pip install "cryptography==50.0.2"
python my_project.py results/run-1
"""

import argparse
import csv
import os
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cryptography

if int(cryptography.__version__.split('.')[0]) < 50:
    raise SystemExit('Install the required version: pip install "cryptography>=50"')

from cryptography.hazmat.backends.openssl.backend import backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import (
    ec, ed25519, mldsa, mlkem, padding, rsa, x25519,
)
from cryptography.hazmat.primitives.ciphers.aead import (
    AESGCM, AESGCMSIV, ChaCha20Poly1305,
)


RAW_HEADER = ['part', 'algorithm', 'operation', 'message_bytes', 'run', 'nanoseconds']


def measure(writer, part, algorithm, operation_name, operation,
            arguments=(), message_bytes=0, run_count=101, prepare_arguments=None):
    """Time each call separately. Save the rows after the measurement finishes."""
    print(f'{part}: {algorithm}, {operation_name}, {message_bytes} bytes', flush=True)
    rows = []
    for run_number in range(run_count):
        if prepare_arguments is not None:
            arguments = prepare_arguments()

        start_time = time.perf_counter_ns()
        result = operation(*arguments)
        end_time = time.perf_counter_ns()

        # Dispose of the result outside the timing, including generated keys.
        del result
        rows.append([part, algorithm, operation_name, message_bytes,
                     run_number, end_time - start_time])
    writer.writerows(rows)


def benchmark_kem(writer, algorithm, generate_key, make_operations):
    # This receiver key is separate from the timed key-generation runs.
    private_key = generate_key()
    public_key = private_key.public_key()
    encapsulate, decapsulate = make_operations(private_key, public_key)
    shared_secret, ciphertext = encapsulate()
    if decapsulate(ciphertext) != shared_secret:
        raise ValueError(f'{algorithm}: shared secrets do not match')

    run_count = 21 if algorithm.startswith('RSA-') else 101
    measure(writer, 'kem', algorithm, 'keygen', generate_key, run_count=run_count)
    measure(writer, 'kem', algorithm, 'encapsulate', encapsulate)
    measure(writer, 'kem', algorithm, 'decapsulate', decapsulate, (ciphertext,))


def rsa_kem_operations(private_key, public_key):
    oaep_padding = padding.OAEP(
        mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None,
    )

    def encapsulate():
        shared_secret = os.urandom(32)
        ciphertext = public_key.encrypt(shared_secret, oaep_padding)
        return shared_secret, ciphertext

    def decapsulate(ciphertext):
        return private_key.decrypt(ciphertext, oaep_padding)

    return encapsulate, decapsulate


def ecdh_operations(private_key, public_key):
    curve = private_key.curve
    exchange_algorithm = ec.ECDH()

    def encapsulate():
        ephemeral_key = ec.generate_private_key(curve)
        shared_secret = ephemeral_key.exchange(exchange_algorithm, public_key)
        ciphertext = ephemeral_key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint,
        )
        return shared_secret, ciphertext

    def decapsulate(ciphertext):
        ephemeral_public_key = ec.EllipticCurvePublicKey.from_encoded_point(curve, ciphertext)
        return private_key.exchange(exchange_algorithm, ephemeral_public_key)

    return encapsulate, decapsulate


def x25519_operations(private_key, public_key):
    def encapsulate():
        ephemeral_key = x25519.X25519PrivateKey.generate()
        shared_secret = ephemeral_key.exchange(public_key)
        ciphertext = ephemeral_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw,
        )
        return shared_secret, ciphertext

    def decapsulate(ciphertext):
        ephemeral_public_key = x25519.X25519PublicKey.from_public_bytes(ciphertext)
        return private_key.exchange(ephemeral_public_key)

    return encapsulate, decapsulate


def mlkem_operations(private_key, public_key):
    return public_key.encapsulate, private_key.decapsulate


def run_key_establishment(writer):
    for key_size in (3072, 7680):
        def generate_key(key_size=key_size):
            return rsa.generate_private_key(public_exponent=65537, key_size=key_size)

        benchmark_kem(writer, f'RSA-OAEP-{key_size}', generate_key, rsa_kem_operations)

    for curve_name, curve in [('P-256', ec.SECP256R1()),
                              ('P-384', ec.SECP384R1()),
                              ('P-521', ec.SECP521R1())]:
        def generate_key(curve=curve):
            return ec.generate_private_key(curve)

        benchmark_kem(writer, f'ECDH-{curve_name}', generate_key, ecdh_operations)

    benchmark_kem(writer, 'X25519', x25519.X25519PrivateKey.generate, x25519_operations)
    benchmark_kem(writer, 'ML-KEM-768', mlkem.MLKEM768PrivateKey.generate, mlkem_operations)
    benchmark_kem(writer, 'ML-KEM-1024', mlkem.MLKEM1024PrivateKey.generate, mlkem_operations)


def benchmark_signature(writer, algorithm, generate_key, message, extra_arguments=()):
    private_key = generate_key()
    public_key = private_key.public_key()
    signature = private_key.sign(message, *extra_arguments)
    public_key.verify(signature, message, *extra_arguments)

    run_count = 21 if algorithm.startswith('RSA-') else 101
    measure(writer, 'signature', algorithm, 'keygen', generate_key, run_count=run_count)
    measure(writer, 'signature', algorithm, 'sign', private_key.sign,
            (message, *extra_arguments))
    measure(writer, 'signature', algorithm, 'verify', public_key.verify,
            (signature, message, *extra_arguments))


def run_signatures(writer):
    # All signature algorithms use this same 1 KiB message.
    message = os.urandom(1024)
    signature_hash = hashes.SHA256()
    pss_padding = padding.PSS(
        mgf=padding.MGF1(hashes.SHA256()), salt_length=signature_hash.digest_size,
    )
    for key_size in (3072, 7680):
        def generate_key(key_size=key_size):
            return rsa.generate_private_key(public_exponent=65537, key_size=key_size)

        benchmark_signature(writer, f'RSA-PSS-{key_size}', generate_key,
                            message, (pss_padding, signature_hash))

    curve_settings = [
        ('P-256', ec.SECP256R1(), hashes.SHA256()),
        ('P-384', ec.SECP384R1(), hashes.SHA384()),
        ('P-521', ec.SECP521R1(), hashes.SHA512()),
    ]
    for curve_name, curve, signature_hash in curve_settings:
        def generate_key(curve=curve):
            return ec.generate_private_key(curve)

        benchmark_signature(writer, f'ECDSA-{curve_name}', generate_key,
                            message, (ec.ECDSA(signature_hash),))

    for algorithm, key_class in [
        ('Ed25519', ed25519.Ed25519PrivateKey),
        ('ML-DSA-44', mldsa.MLDSA44PrivateKey),
        ('ML-DSA-65', mldsa.MLDSA65PrivateKey),
        ('ML-DSA-87', mldsa.MLDSA87PrivateKey),
    ]:
        benchmark_signature(writer, algorithm, key_class.generate, message)


def run_authenticated_encryption(writer):
    algorithms = [
        ('AES-128-GCM', AESGCM, 16),
        ('AES-256-GCM', AESGCM, 32),
        ('ChaCha20-Poly1305', ChaCha20Poly1305, 32),
        ('AES-256-GCM-SIV', AESGCMSIV, 32),
    ]
    for algorithm, cipher_class, key_bytes in algorithms:
        for message_bytes in (64, 1024, 16384, 1048576):
            cipher = cipher_class(os.urandom(key_bytes))
            message = os.urandom(message_bytes)
            decryption_nonce = os.urandom(12)
            ciphertext = cipher.encrypt(decryption_nonce, message, None)
            if cipher.decrypt(decryption_nonce, ciphertext, None) != message:
                raise ValueError(f'{algorithm}: decrypted message does not match')

            def prepare_encryption():
                # Nonce generation is explicitly outside the timed call.
                return os.urandom(12), message, None

            measure(writer, 'aead', algorithm, 'encrypt', cipher.encrypt,
                    message_bytes=message_bytes, prepare_arguments=prepare_encryption)
            measure(writer, 'aead', algorithm, 'decrypt', cipher.decrypt,
                    (decryption_nonce, ciphertext, None), message_bytes=message_bytes)


def write_summary(output_directory):
    measurements = defaultdict(list)
    with (output_directory / 'raw.csv').open(newline='') as raw_file:
        for row in csv.DictReader(raw_file):
            if int(row['run']) == 0:
                continue
            group = (row['part'], row['algorithm'], row['operation'], row['message_bytes'])
            measurements[group].append(int(row['nanoseconds']))

    with (output_directory / 'summary.csv').open('w', newline='') as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(['part', 'algorithm', 'operation', 'message_bytes',
                         'median_ms', 'iqr_ms'])
        for group, timings in measurements.items():
            quartiles = statistics.quantiles(timings, n=4)
            median_ms = statistics.median(timings) / 1_000_000
            iqr_ms = (quartiles[2] - quartiles[0]) / 1_000_000
            writer.writerow([*group, median_ms, iqr_ms])


def main():
    parser = argparse.ArgumentParser(description='Run all CryptoBench measurements.')
    parser.add_argument('output_directory', type=Path, help='For example: results/run-1')
    arguments = parser.parse_args()
    output_directory = arguments.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents accidentally replacing an earlier run.
    with (output_directory / 'raw.csv').open('x', newline='', buffering=1) as raw_file:
        writer = csv.writer(raw_file)
        writer.writerow(RAW_HEADER)
        run_key_establishment(writer)
        run_signatures(writer)
        run_authenticated_encryption(writer)

    write_summary(output_directory)
    environment = [
        f'Python: {platform.python_version()}',
        f'cryptography: {cryptography.__version__}',
        f'OpenSSL used by cryptography: {backend.openssl_version_text()}',
        f'Operating system: {platform.platform()}',
        f'Architecture: {platform.machine()}',
        f'Processor (may be blank): {platform.processor()}',
        f'Logical CPUs visible to Python: {os.cpu_count()}',
        '',
        'Record CPU model, physical core count, RAM and power mode manually.',
        'Describe the second environment, including VM hypervisor, cores and RAM if used.',
    ]
    (output_directory / 'environment.txt').write_text('\n'.join(environment) + '\n')
    print(f'Finished. Results saved in {output_directory.resolve()}')


if __name__ == '__main__':
    main()
