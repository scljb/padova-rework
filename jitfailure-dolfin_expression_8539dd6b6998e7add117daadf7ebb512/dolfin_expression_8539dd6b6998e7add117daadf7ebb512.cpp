
// Based on https://gcc.gnu.org/wiki/Visibility
#if defined _WIN32 || defined __CYGWIN__
    #ifdef __GNUC__
        #define DLL_EXPORT __attribute__ ((dllexport))
    #else
        #define DLL_EXPORT __declspec(dllexport)
    #endif
#else
    #define DLL_EXPORT __attribute__ ((visibility ("default")))
#endif

#include <dolfin/function/Expression.h>
#include <dolfin/math/basic.h>
#include <Eigen/Dense>


// cmath functions
using std::cos;
using std::sin;
using std::tan;
using std::acos;
using std::asin;
using std::atan;
using std::atan2;
using std::cosh;
using std::sinh;
using std::tanh;
using std::exp;
using std::frexp;
using std::ldexp;
using std::log;
using std::log10;
using std::modf;
using std::pow;
using std::sqrt;
using std::ceil;
using std::fabs;
using std::floor;
using std::fmod;
using std::max;
using std::min;

const double pi = DOLFIN_PI;


namespace dolfin
{
  class dolfin_expression_8539dd6b6998e7add117daadf7ebb512 : public Expression
  {
     public:
       double Rp;
double Rd;
double L;
std::shared_ptr<dolfin::GenericFunction> generic_function_g;
std::shared_ptr<dolfin::GenericFunction> generic_function_dg;


       dolfin_expression_8539dd6b6998e7add117daadf7ebb512()
       {
            
       }

       void eval(Eigen::Ref<Eigen::VectorXd> values, Eigen::Ref<const Eigen::VectorXd> x) const override
       {
          double dg;
            generic_function_dg->eval(Eigen::Map<Eigen::Matrix<double, 1, 1>>(&dg), x);
          double g;
            generic_function_g->eval(Eigen::Map<Eigen::Matrix<double, 1, 1>>(&g), x);
          values[0] = Rp * pow(Rd/Rp, x[0]/L) * (g * log(Rd/Rp)/L + dg);

       }

       void set_property(std::string name, double _value) override
       {
          if (name == "Rp") { Rp = _value; return; }          if (name == "Rd") { Rd = _value; return; }          if (name == "L") { L = _value; return; }
       throw std::runtime_error("No such property");
       }

       double get_property(std::string name) const override
       {
          if (name == "Rp") return Rp;          if (name == "Rd") return Rd;          if (name == "L") return L;
       throw std::runtime_error("No such property");
       return 0.0;
       }

       void set_generic_function(std::string name, std::shared_ptr<dolfin::GenericFunction> _value) override
       {
          if (name == "g") { generic_function_g = _value; return; }          if (name == "dg") { generic_function_dg = _value; return; }
       throw std::runtime_error("No such property");
       }

       std::shared_ptr<dolfin::GenericFunction> get_generic_function(std::string name) const override
       {
          if (name == "g") return generic_function_g;          if (name == "dg") return generic_function_dg;
       throw std::runtime_error("No such property");
       }

  };
}

extern "C" DLL_EXPORT dolfin::Expression * create_dolfin_expression_8539dd6b6998e7add117daadf7ebb512()
{
  return new dolfin::dolfin_expression_8539dd6b6998e7add117daadf7ebb512;
}

