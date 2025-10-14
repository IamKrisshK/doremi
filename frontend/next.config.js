/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,

  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: 'https://doremi-backend-oww2.onrender.com/:path*', // proxy API calls
      },
    ];
  },
  images: {
    domains: ['your-image-domain.com'],
  },
};

module.exports = nextConfig;
