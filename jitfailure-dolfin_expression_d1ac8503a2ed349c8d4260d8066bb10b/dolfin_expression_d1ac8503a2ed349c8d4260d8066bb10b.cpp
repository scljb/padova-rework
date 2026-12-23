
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
  class dolfin_expression_d1ac8503a2ed349c8d4260d8066bb10b : public Expression
  {
     public:
       double rp;
double rd;
double L;
double x0;
double wp;
double rred;


       dolfin_expression_d1ac8503a2ed349c8d4260d8066bb10b()
       {
            
       }

       void eval(Eigen::Ref<Eigen::VectorXd> values, Eigen::Ref<const Eigen::VectorXd> x) const override
       {
          values[0] = rp * pow(rd/rp, x[0]/L) * (    log(rd/rp)/L * (1 - rred*exp(-pow((x[0]-x0)/wp, 4)))  + rred * exp(-pow((x[0]-x0)/wp, 4)) * 4*pow((x[0]-x0)/wp, 3)/wp);

       }

       void set_property(std::string name, double _value) override
       {
          if (name == "rp") { rp = _value; return; }          if (name == "rd") { rd = _value; return; }          if (name == "L") { L = _value; return; }          if (name == "x0") { x0 = _value; return; }          if (name == "wp") { wp = _value; return; }          if (name == "rred") { rred = _value; return; }
       throw std::runtime_error("No such property");
       }

       double get_property(std::string name) const override
       {
          if (name == "rp") return rp;          if (name == "rd") return rd;          if (name == "L") return L;          if (name == "x0") return x0;          if (name == "wp") return wp;          if (name == "rred") return rred;
       throw std::runtime_error("No such property");
       return 0.0;
       }

       void set_generic_function(std::string name, std::shared_ptr<dolfin::GenericFunction> _value) override
       {

       throw std::runtime_error("No such property");
       }

       std::shared_ptr<dolfin::GenericFunction> get_generic_function(std::string name) const override
       {

       throw std::runtime_error("No such property");
       }

  };
}

extern "C" DLL_EXPORT dolfin::Expression * create_dolfin_expression_d1ac8503a2ed349c8d4260d8066bb10b()
{
  return new dolfin::dolfin_expression_d1ac8503a2ed349c8d4260d8066bb10b;
}

