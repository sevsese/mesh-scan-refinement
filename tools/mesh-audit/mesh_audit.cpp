#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <boost/iterator/function_output_iterator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace PMP = CGAL::Polygon_mesh_processing;
using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = Kernel::Point_3;
using Coordinates = std::array<double, 3>;
using Face = std::array<std::size_t, 3>;
using Edge = std::array<std::size_t, 2>;

struct Soup {
  std::vector<Point> points;
  std::vector<Face> faces;
};

std::uint32_t little_u32(const unsigned char* b) {
  return std::uint32_t(b[0]) | (std::uint32_t(b[1]) << 8) | (std::uint32_t(b[2]) << 16)
       | (std::uint32_t(b[3]) << 24);
}

double little_float(const unsigned char* b) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  const std::uint32_t bits = little_u32(b);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void expect(std::istream& stream, const char* keyword) {
  std::string token;
  if (!(stream >> token) || token != keyword)
    throw std::runtime_error(std::string("Invalid ASCII STL, expected ") + keyword);
}

Soup read_stl(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("Cannot open input STL");
  const auto size = in.tellg();
  in.seekg(0);
  std::array<unsigned char, 84> header{};
  const bool has_header = bool(in.read(reinterpret_cast<char*>(header.data()), header.size()));
  const auto count = little_u32(header.data() + 80);
  const bool binary = has_header && size == std::streamoff(84 + std::uint64_t(count)*50);
  Soup soup;
  std::map<Coordinates, std::size_t> ids;
  auto append = [&](const std::array<Coordinates, 3>& triangle) {
    Face face;
    for (std::size_t i = 0; i < 3; ++i) {
      const auto& p = triangle[i];
      for (double x : p)
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite STL vertex");
      auto entry = ids.emplace(p, soup.points.size());
      if (entry.second) soup.points.emplace_back(p[0], p[1], p[2]);
      face[i] = entry.first->second;
    }
    soup.faces.push_back(face);
  };
  if (binary) {
    soup.faces.reserve(count);
    for (std::uint32_t f = 0; f < count; ++f) {
      std::array<unsigned char, 50> record;
      if (!in.read(reinterpret_cast<char*>(record.data()), record.size()))
        throw std::runtime_error("Truncated binary STL record");
      std::array<Coordinates, 3> triangle;
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          triangle[i][j] = little_float(record.data() + 12 + 12*i + 4*j);
      append(triangle);
    }
  } else {
    in.clear();
    in.seekg(0);
    std::string token, line;
    expect(in, "solid");
    for (;;) {
      std::getline(in, line);  // the solid's optional name
      while (in >> token && token == "facet") {
        expect(in, "normal");
        double nx, ny, nz;
        if (!(in >> nx >> ny >> nz)) throw std::runtime_error("Invalid facet normal");
        expect(in, "outer");
        expect(in, "loop");
        std::array<Coordinates, 3> triangle;
        for (auto& p : triangle) {
          expect(in, "vertex");
          if (!(in >> p[0] >> p[1] >> p[2])) throw std::runtime_error("Invalid STL vertex");
        }
        expect(in, "endloop");
        expect(in, "endfacet");
        append(triangle);
      }
      if (!in || token != "endsolid") throw std::runtime_error("Invalid ASCII STL or binary length");
      std::getline(in, line);
      if (!(in >> token)) break;
      if (token != "solid") throw std::runtime_error("Unexpected text after endsolid");
    }
  }
  if (soup.faces.empty()) throw std::runtime_error("Empty STL");
  return soup;
}

std::size_t duplicate_face_count(std::vector<Face> canonical) {
  for (auto& f : canonical) std::sort(f.begin(), f.end());
  std::sort(canonical.begin(), canonical.end());
  return std::distance(std::unique(canonical.begin(), canonical.end()), canonical.end());
}

std::size_t boundary_edge_count(const std::vector<Face>& faces) {
  // On a validated oriented manifold, each boundary edge occurs exactly once.
  std::vector<Edge> edges;
  edges.reserve(3*faces.size());
  for (const auto& f : faces) {
    for (std::size_t i = 0; i < 3; ++i) {
      const auto a = f[i], b = f[(i+1)%3];
      edges.push_back({std::min(a,b), std::max(a,b)});
    }
  }
  std::sort(edges.begin(), edges.end());
  const auto edge_count = std::unique(edges.begin(), edges.end()) - edges.begin();
  return 2*std::size_t(edge_count) - edges.size();
}

int audit(const Soup& soup, bool require_closed) {
  std::size_t degenerate = 0;
  for (const auto& f : soup.faces)
    if (CGAL::collinear(soup.points[f[0]], soup.points[f[1]], soup.points[f[2]])) ++degenerate;
  const auto duplicates = duplicate_face_count(soup.faces);
  std::cout << "faces=" << soup.faces.size() << "\nvertices=" << soup.points.size()
            << "\ndegenerate_faces=" << degenerate << "\nduplicate_faces=" << duplicates << '\n';
  if (duplicates || degenerate) {
    std::cout << "status=invalid_faces\n";
    return 1;
  }
  if (!PMP::is_polygon_soup_a_polygon_mesh(soup.faces)) {
    std::cout << "status=invalid_topology\n";
    return 1;
  }
  const auto boundary = boundary_edge_count(soup.faces);
  std::cout << "boundary_edges=" << boundary << '\n';

  std::size_t intersections = 0;
  auto record = [&](const std::pair<std::size_t, std::size_t>& pair) {
    if (intersections < 10) {
      std::cout << "pair=" << std::min(pair.first, pair.second) << ',' << std::max(pair.first, pair.second) << '\n';
    }
    ++intersections;
  };
  PMP::triangle_soup_self_intersections<CGAL::Sequential_tag>(soup.points, soup.faces,
      boost::make_function_output_iterator(record));
  std::cout << "intersection_pairs=" << intersections << '\n';
  const bool failed = intersections || (require_closed && boundary);
  std::cout << "status=" << (failed ? "failed" : "passed") << '\n';
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  const bool require_closed = argc == 3 && std::string(argv[1]) == "--require-closed";
  if ((argc != 2 && !require_closed) || std::string(argv[1]) == "--help") {
    std::cerr << "Usage: mesh-audit [--require-closed] INPUT.stl\n";
    return argc == 2 ? 0 : 2;
  }
  try {
    return audit(read_stl(argv[argc-1]), require_closed);
  } catch (const std::exception& e) {
    std::cerr << "mesh-audit: " << e.what() << '\n';
    return 2;
  }
}
